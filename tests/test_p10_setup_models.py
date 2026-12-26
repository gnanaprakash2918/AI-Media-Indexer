import hashlib
import json
import sys
from pathlib import Path

import pytest

from indexer.providers import local
from tools import setup_models as setup
from tools import weights


async def test_model_operation_checks_owner_approval_and_busy_state(workspace, monkeypatch):
    from types import SimpleNamespace

    from fastapi import HTTPException

    from indexer.api.routes import models
    from tools import model_settings

    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()), client=None)
    with pytest.raises(HTTPException) as denied:
        models.owner(req)
    assert denied.value.status_code == 404
    action = models.ModelAction(action="download", key="image")
    with pytest.raises(HTTPException) as denied:
        await models.change_model(req, action)
    assert denied.value.status_code == 422
    action.accepted = True
    req.app.state.model_task = SimpleNamespace(done=lambda: False)
    with pytest.raises(HTTPException) as busy:
        await models.change_model(req, action)
    assert busy.value.status_code == 429
    req.app.state.model_task = None

    def fail(*args):
        raise ValueError("private filesystem path")

    monkeypatch.setattr(model_settings, "apply", fail)
    await models.change_model(req, action)
    with pytest.raises(ValueError):
        await req.app.state.model_task
    info = await models.catalog(req)
    assert info["operation"] == {"key": "image", "action": "download", "state": "failed"}
    assert "private filesystem path" not in str(info)


def test_settings_urls_identify_the_primary_model_and_never_a_shared_dependency(workspace):
    from tools import model_settings as manager

    choices = manager.options()
    urls = [item["url"] for item in choices.values() if item["url"]]
    assert len(urls) == len(set(urls))
    for clip in ("gemma", "qwen"):
        url = manager.HF + setup.clip_models.MODELS[clip]["model"]
        assert manager.resolve("clip/" + clip, url)["key"] == "clip/" + clip
        with pytest.raises(ValueError):
            manager.resolve("clip/" + clip, choices["clip-rerank"]["url"])


def test_settings_only_downloads_named_pinned_releases(workspace, monkeypatch):
    from tools import model_settings as manager
    from tools import query_faces

    monkeypatch.setattr(query_faces, "ROOT", Path("manual"))

    files = workspace["reranker"]
    choice = manager.options()["reranker"]
    assert not choice["present"] and choice["downloadable"]
    source = "https://huggingface.co/" + files["repo"]
    calls = []

    def provide(url, part, size):
        calls.append(url)
        name = url.split(files["revision"] + "/")[1]
        part.write_bytes(("reranker/" + name).encode())

    monkeypatch.setattr(weights, "fetch", provide)
    for url in [source + ".invalid", "http://localhost", source + "?revision=other"]:
        with pytest.raises(ValueError):
            manager.resolve("reranker", url)
    assert not calls
    manager.apply(manager.resolve("reranker", source), "download")
    assert calls and all(url.startswith(source + "/resolve/" + files["revision"]) for url in calls)
    assert manager.options()["reranker"]["present"]
    assert not Path(".env").exists()
    with pytest.raises(ValueError):
        manager.apply(choice, "select")
    assert manager.options()["face/query-decompose"]["manual"]


def test_settings_switch_checks_weights_runtime_and_compatible_family(workspace, monkeypatch):
    from indexer.db.session import Settings
    from tools import model_settings as manager

    Path(".env").write_text("VOICE_GROUPING=auto\n")
    bundle = setup.Bundle(Path(".local/models/people"), {"model": spec(b"abc")})
    choice = manager.options()["voice/hybrid"]
    with pytest.raises(ValueError):
        manager.resolve("face/main", manager.options()["voice/wespeaker"]["url"])
    monkeypatch.setattr(setup, "selected", lambda *a, **kw: {"voice": bundle})
    monkeypatch.setattr(manager, "compatible", lambda *a: True)
    with pytest.raises(ValueError):
        manager.apply(choice, "select")
    bundle.root.mkdir(parents=True)
    (bundle.root / "model").write_bytes(b"xyz")
    with pytest.raises(ValueError):
        manager.apply(choice, "select")
    assert Settings().voice_grouping == "auto"
    (bundle.root / "model").write_bytes(b"abc")
    monkeypatch.setattr(manager, "compatible", lambda *a: False)
    with pytest.raises(ValueError):
        manager.apply(choice, "select")
    monkeypatch.setattr(manager, "compatible", lambda *a: True)
    manager.apply(choice, "select")
    assert Settings().voice_grouping == "hybrid"


def spec(data):
    return {"size": len(data), "oid": hashlib.sha256(data).hexdigest()}


def test_compact_only_verified_unique_model_files(tmp_path, monkeypatch):
    from tools import model_storage

    root = tmp_path / "models"
    root.mkdir()
    data = b"weights" * 200000
    model = root / "large.bin"
    model.write_bytes(data)
    small = root / "config"
    small.write_bytes(b"config")
    files = {model.name: spec(data), small.name: spec(b"config")}
    bundle = setup.Bundle(root, files)
    monkeypatch.setattr(weights, "ROOT", root)
    monkeypatch.setattr(setup, "selected", lambda *args: {"demo": bundle, "other": bundle})
    calls = []
    monkeypatch.setattr(model_storage, "change", lambda p, expand: calls.append((p, expand)))
    monkeypatch.setattr(model_storage, "allocated", lambda p: p.stat().st_size)
    setup.main(["compact", "demo"])
    assert calls == [(model, False)]
    setup.main(["expand", "demo"])
    assert calls[-1] == (model, True)
    small.write_bytes(b"edited")
    with pytest.raises(ValueError, match="differs"):
        setup.main(["compact", "demo"])
    assert len(calls) == 2


def test_compact_skips_linked_files_and_detects_damage(tmp_path, monkeypatch):
    from tools import model_storage

    monkeypatch.setattr(weights, "ROOT", tmp_path)
    model = tmp_path / "large.bin"
    data = b"weights" * 200000
    model.write_bytes(data)
    (tmp_path / "other").hardlink_to(model)
    standalone = tmp_path / "standalone"
    standalone.write_bytes(data)
    bundle = setup.Bundle(tmp_path, {p.name: spec(data) for p in (model, standalone)})
    monkeypatch.setattr(setup, "selected", lambda *args: {"demo": bundle})
    monkeypatch.setattr(model_storage, "allocated", lambda p: p.stat().st_size)
    monkeypatch.setattr(model_storage, "change", lambda p, expand: p.write_bytes(b"broken"))
    with pytest.raises(ValueError, match="verification"):
        setup.main(["compact", "demo"])
    assert model.read_bytes() == data
    assert standalone.read_bytes() == b"broken"


@pytest.mark.skipif(sys.platform != "win32", reason="Uses Windows compact.exe")
def test_windows_model_storage_round_trip(tmp_path, monkeypatch):
    from tools import model_storage

    monkeypatch.setattr(weights, "ROOT", tmp_path)
    model = tmp_path / "test weights.bin"
    data = bytes(range(256)) * 8192
    model.write_bytes(data)
    files = [(model, spec(data))]
    original = model_storage.allocated(model)
    model_storage.resize(files, expand=False)
    compact = model_storage.allocated(model)
    assert compact < original and model.read_bytes() == data
    model_storage.resize(files, expand=False)
    assert model_storage.allocated(model) == compact
    model_storage.resize(files, expand=True)
    assert model_storage.allocated(model) == original and model.read_bytes() == data


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    defaults = json.loads(weights.LOCK.read_bytes())
    monkeypatch.chdir(tmp_path)
    Path("profiles").mkdir()
    for key, model in defaults.items():
        for name in model["files"]:
            data = f"{key}/{name}".encode()
            model["files"][name] = spec(data)
            path = Path("bundle", key, model["revision"], name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    weights.LOCK.write_text(json.dumps(defaults))
    local.active_models.cache_clear()
    yield defaults
    local.active_models.cache_clear()


def test_plan_and_offline_setup_use_real_layout(workspace, monkeypatch, capsys):
    monkeypatch.setattr(weights, "fetch", lambda *a: pytest.fail("Unexpected network"))
    setup.main(["plan", "all"])
    report = capsys.readouterr().out
    for name in ("speech", "text_index", "clip-qwen", "rag", "mask", "wespeaker"):
        assert name in report
    assert not Path(".local").exists()
    command = ["install", "--from-dir", "bundle"]
    setup.main(command)
    before = {p: p.stat().st_mtime_ns for p in weights.ROOT.rglob("*") if p.is_file()}
    setup.main(command)
    setup.main(["check"])
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in before.items())
    for key in workspace:
        assert local.installed(key)
        assert weights.check(key) == weights.ROOT / key / workspace[key]["revision"]


def test_offline_import_rejects_wrong_digest_and_preserves_existing(workspace):
    src = Path("bundle/speech", workspace["speech"]["revision"])
    (src / "model.bin").write_bytes(b"X" * len(b"speech/model.bin"))
    with pytest.raises(ValueError, match="model.bin"):
        setup.main(["install", "speech", "--from-dir", str(src)])
    target = weights.directory("speech") / "model.bin"
    assert not target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"keep")
    with pytest.raises(ValueError, match="model.bin"):
        setup.main(["install", "speech"])
    assert target.read_bytes() == b"keep"
    with pytest.raises(ValueError, match="speech"):
        setup.main(["check", "speech"])


def test_download_uses_locked_revision_and_skips_verified_assets(workspace, monkeypatch):
    calls = []

    def fetch(url, part, size):
        calls.append(url)
        name = url.split(workspace["image"]["revision"] + "/")[1]
        part.write_bytes(f"image/{name}".encode())

    monkeypatch.setattr(weights, "fetch", fetch)
    setup.main(["install", "image"])
    setup.main(["install", "image"])
    assert len(calls) == len(workspace["image"]["files"])
    assert weights.check("image").is_dir()


def test_swap_is_reversible_and_keeps_model_spaces_separate(workspace, monkeypatch):
    setup.main(["install", "--from-dir", "bundle"])
    original = weights.directory("image")
    previous = local.image_space()
    text = local.text_space()
    other = Path("bundle/image", workspace["image"]["revision"])
    (other / "onnx/vision_model_fp16.onnx").write_bytes(b"another vision tower")
    (other / "untrusted.py").write_text("ignored")
    setup.main(["swap", "image", str(other), "--license-ref", "approved-local"])
    # A long-lived worker keeps its old space. A new child of that worker must
    # refuse to return vectors for the newly selected checkpoint.
    assert local.image_space() == previous
    with monkeypatch.context() as child:
        child.setenv("INDEXER_MODEL_SET", local.model_environment()["INDEXER_MODEL_SET"])
        with pytest.raises(ValueError, match="restart"):
            weights.check("image")
    local.active_models.cache_clear()
    assert local.image_space() != previous
    assert local.text_space() == text
    active = weights.check("image")
    assert local.installed("image") and active != original
    assert not (active / "untrusted.py").exists()
    assert (active / "onnx/vision_model_fp16.onnx").read_bytes() == b"another vision tower"
    assert local.image_space().endswith(active.name)
    (other / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        setup.main(["swap", "image", str(other), "--license-ref", "approved-local"])
    assert weights.check("image") == active
    setup.main(["swap", "image", "default"])
    local.active_models.cache_clear()
    assert weights.check("image") == original
    assert local.image_space() == previous and active.exists()


def test_speech_swap_requires_explicit_approval_and_records_its_revision(workspace):
    setup.main(["install", "speech", "--from-dir", "bundle"])
    assert local.speech_codec() == "whisper-large-v3-turbo"
    other = Path("bundle/speech", workspace["speech"]["revision"])
    (other / "model.bin").write_bytes(b"alternative")
    with pytest.raises(ValueError, match="license-ref"):
        setup.main(["swap", "speech", str(other)])
    setup.main(["swap", "speech", str(other), "--license-ref", "approved-local"])
    local.active_models.cache_clear()
    assert local.speech_codec() == "whisper-" + weights.check("speech").name
    assert local.automatic_speech(local.speech_codec())
    assert local.automatic_speech("whisper-large-v3-turbo")
    assert not local.automatic_speech("srt")
    setup.main(["swap", "speech", "default"])
    local.active_models.cache_clear()
    assert local.speech_codec() == "whisper-large-v3-turbo"


def test_swap_checks_files_before_touching_settings(workspace):
    env = Path(".env")
    original = "# keep this\nPROFILE=fixture\nCLIP_MODEL=gemma\n"
    env.write_text(original)
    with pytest.raises(ValueError):
        setup.main(["swap", "clip", "qwen"])
    assert env.read_text() == original
    setup.main(["swap", "clip", "off"])
    assert env.read_text() == original.replace("gemma", "off")
    with pytest.raises(ValueError):
        setup.main(["swap", "voice", "unrecognized"])
    assert "VOICE_GROUPING" not in env.read_text()


def test_clip_and_voice_choices_reach_settings(workspace, monkeypatch):
    from indexer.db.session import Settings
    from tools import clip_models, track_models

    monkeypatch.delenv("CLIP_MODEL", raising=False)
    monkeypatch.delenv("VOICE_GROUPING", raising=False)
    env = Path(".env")
    env.write_text("PROFILE=fixture\nAUTH_MODE=local\n")
    for key in ("qwen", "rerank"):
        data = key.encode()
        model = {"revision": "b" * 40, "files": {"model.safetensors": spec(data)}}
        monkeypatch.setitem(clip_models.MODELS, key, model)
        folder = Path("bundle", "clip-" + key)
        folder.mkdir()
        (folder / "model.safetensors").write_bytes(data)
    for name in track_models.WEIGHTS["wespeaker"]:
        path = Path("bundle/people", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        monkeypatch.setitem(track_models.FILES, name, (spec(name.encode())["oid"], "unused"))
    setup.main(
        ["install", "image", "clip-qwen", "clip-rerank", "wespeaker", "--from-dir", "bundle"]
    )
    clip_models.verify("qwen")
    assert track_models.ready("wespeaker")
    setup.main(["swap", "clip", "qwen"])
    setup.main(["swap", "voice", "wespeaker"])
    assert Settings().clip_model == "qwen"
    assert Settings().voice_grouping == "wespeaker"
    assert not clip_models.root("gemma").exists()


def test_offline_only_face_assets_never_trigger_downloads(workspace, monkeypatch):
    from tools import query_faces

    data = b"approved"
    root = Path.cwd() / "external-face-directory"
    monkeypatch.setattr(query_faces, "ROOT", root)
    monkeypatch.setattr(query_faces, "CHECKSUMS", {"det_10g.onnx": spec(data)["oid"]})
    assert "buffalo_l" not in setup.selected(["all"])
    with pytest.raises(ValueError, match="--from-dir"):
        setup.main(["install", "buffalo_l"])
    Path("bundle/det_10g.onnx").write_bytes(data)
    setup.main(["install", "buffalo_l", "--from-dir", "bundle"])
    assert (root / "det_10g.onnx").read_bytes() == data


def test_stage_defaults_when_custom_model_was_installed_first(workspace):
    source = Path("bundle/text_index", workspace["text_index"]["revision"])
    setup.main(["swap", "text_index", str(source), "--license-ref", "approved-local"])
    active = weights.check("text_index")
    with pytest.raises(ValueError, match="Missing"):
        setup.main(["swap", "text_index", "default"])
    setup.main(["install", "text_index", "--defaults", "--from-dir", "bundle"])
    assert weights.check("text_index") == active
    setup.main(["swap", "text_index", "default"])
    assert weights.check("text_index").name == workspace["text_index"]["revision"]


def test_rejects_unsafe_selection_before_writing(workspace):
    from indexer.providers import model_files

    source = Path("bundle/reranker", workspace["reranker"]["revision"])
    setup.main(["swap", "reranker", str(source), "--license-ref", "test"])
    choices = model_files.overrides()
    files = choices["reranker"]["files"]
    files["../outside"] = spec(b"untrusted")
    choices["reranker"]["revision"] = model_files.revision(files)
    model_files.OVERRIDES.write_text(json.dumps(choices))
    with pytest.raises(ValueError, match="Invalid local model selection"):
        setup.main(["install", "reranker"])
    assert not (weights.ROOT / "reranker/outside").exists()


@pytest.mark.parametrize(
    "partial", [b"X" * 16, b"too much data for this file", b"speech/", b"speech/model.bin"]
)
def test_download_recovers_corruption_and_resumes_prefix(workspace, monkeypatch, partial):
    from contextlib import contextmanager

    import httpx

    setup.main(["install", "speech", "--from-dir", "bundle"])
    target = weights.directory("speech") / "model.bin"
    data = target.read_bytes()
    target.unlink()
    part = target.with_suffix(".bin.part")
    part.write_bytes(partial)
    calls = []

    @contextmanager
    def stream(method, url, *, headers, **kwargs):
        assert method == "GET" and url.endswith("/model.bin")
        calls.append(headers["Range"])
        start = int(headers["Range"].split("=")[1].rstrip("-"))
        yield httpx.Response(
            206,
            headers={"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"},
            content=data[start:],
        )

    monkeypatch.setattr(httpx, "stream", stream)
    setup.main(["install", "speech"])
    assert target.read_bytes() == data and not part.exists()
    if data == partial:
        assert not calls
    elif data.startswith(partial):
        assert calls == [f"bytes={len(partial)}-"]
    else:
        assert calls == ["bytes=0-"]
        assert [p.read_bytes() for p in part.parent.glob("model.bin.part.invalid-*")] == [partial]


def test_shared_gpu_installation_is_frozen():
    from tools.release import allowed

    expected = set(Path("profiles/gpu.in").read_text().splitlines())
    lock = Path("profiles/gpu.lock").read_text()
    pins = {
        line.split()[0] for line in lock.splitlines() if line and not line.startswith((" ", "#"))
    }
    assert expected <= pins
    assert {"torch==2.10.0+cu128", "torchvision==0.25.0+cu128"} <= pins
    assert all("==" in pin for pin in pins)
    assert lock.count("    --hash=sha256:") >= len(pins)
    assert "https://download.pytorch.org/whl/cu128" in lock
    assert all(allowed(f"profiles/gpu.{ext}") for ext in ("in", "lock"))
    for path in ["docs/ui.md", "docs/models.md"]:
        assert "profiles/gpu.lock" in Path(path).read_text(encoding="utf-8")
