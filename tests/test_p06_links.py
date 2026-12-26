import asyncio
import io
import subprocess
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from indexer.api.main import create_app
from indexer.db.session import settings
from indexer.media import hosted
from indexer.media.probe import probe
from indexer.worker.scheduler import claim
from indexer.worker.stages.index import index
from tools.make_fixture import make
from tools.seed import seed


@pytest.mark.parametrize(
    "url",
    [
        "file:///video.mp4",
        "https://owner:secret@example.org/watch",
        "https://127.0.0.1/media",
        "http://[::ffff:127.0.0.1]/watch",
        "http://localhost:18001/",
        "https://example.org:8443/path",
        "https://example.org\n/secret",
        "ytsearch:video",
        "https://169.254.169.254/",
    ],
)
def test_reject_non_public_links(url):
    with pytest.raises(ValueError):
        hosted.validate_url(url)


def test_resolved_connections_checked_including_redirects():
    hosted.guard("socket.connect", (None, ("8.8.8.8", 443)))
    for dest in (
        "::1",
        "192.168.1.1",
        "10.0.0.1",
        "169.254.169.254",
        "::ffff:10.0.0.2",
        "224.0.0.1",
        "100.64.0.1",
        "fe80::1",
        "fd12::1",
    ):
        with pytest.raises(PermissionError):
            hosted.guard("socket.connect", (None, (dest, 80)))
    with pytest.raises(PermissionError):
        hosted.guard("socket.connect", (None, ("8.8.8.8", 22)))
    with pytest.raises(PermissionError):
        hosted.guard("subprocess.Popen", ("ffmpeg", [], None, None))


def test_real_downloader_and_generic_extractor_with_synthetic_http(tmp_path, monkeypatch):
    from yt_dlp import YoutubeDL
    from yt_dlp.networking import Response

    url = "https://example.org/video.mp4?signature=private"
    movie, _ = make(tmp_path)

    def respond(self, request):
        assert request.url == url
        return Response(io.BytesIO(movie.read_bytes()), url, {"Content-Type": "video/mp4"})

    monkeypatch.setattr(YoutubeDL, "urlopen", respond)
    assert hosted.fetch(url, tmp_path) == "Hosted video"
    assert probe(hosted.remux(tmp_path))["duration_ms"] == 14000
    monkeypatch.setattr(hosted, "MAX_BYTES", 1024)
    limited = tmp_path / "limited"
    limited.mkdir()
    with pytest.raises(hosted.TooLarge):
        hosted.fetch(url, limited)


def test_youtube_selection_download_and_merge_with_synthetic_responses(tmp_path, monkeypatch):
    from yt_dlp import YoutubeDL
    from yt_dlp.extractor.youtube import YoutubeIE
    from yt_dlp.networking import Response

    movie, _ = make(tmp_path)
    audio = tmp_path / "tone.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=14",
            "-c:a",
            "aac",
            str(audio),
        ],
        check=True,
        timeout=20,
    )
    video_url = "https://example.org/video.mp4"
    audio_url = "https://example.org/tone.m4a"
    caption_url = "https://example.org/subs?lang=ta"
    metadata = {
        "id": "abcdefghijk",
        "title": "Synthetic video",
        "duration": 14,
        "subtitles": {
            "en": [{"ext": "srt", "url": "https://example.org/english"}],
            "ta-IN": [{"ext": "vtt", "url": caption_url}],
        },
        "automatic_captions": {"ta-orig": [{"ext": "vtt", "url": "https://example.org/asr"}]},
        "formats": [
            {"format_id": "1", "url": video_url, "vcodec": "avc1", "acodec": "none"},
            {"format_id": "2", "url": audio_url, "vcodec": "none", "acodec": "aac"},
        ],
    }

    def respond(self, request):
        if request.url == caption_url:
            content = (
                b"WEBVTT\n\n00:00:04.000 --> 00:00:05.300 align:start\n<c>Blue</c> &amp; green\n"
            )
            return Response(io.BytesIO(content), request.url, {})
        path = {video_url: movie, audio_url: audio}[request.url]
        return Response(io.BytesIO(path.read_bytes()), request.url, {})

    monkeypatch.setattr(YoutubeIE, "_real_extract", lambda self, url: metadata.copy())
    monkeypatch.setattr(YoutubeDL, "urlopen", respond)
    url = "https://www.youtube.com/watch?v=abcdefghijk&list=PLexample"
    assert hosted.fetch(url, tmp_path, language="ta") == "Synthetic video"
    side = hosted.read_captions(tmp_path, 14000)
    assert side.language == "ta" and side.source == "host"
    assert side.data == b"1\n00:00:04,000 --> 00:00:05,300\nBlue & green\n"
    assert hosted.read_captions(tmp_path, 2000) is None
    tracks = probe(hosted.remux(tmp_path))["streams"]
    assert {s["codec_type"] for s in tracks} == {"video", "audio"}
    metadata["is_live"] = True
    with pytest.raises(ValueError):
        hosted.fetch(url, tmp_path)
    metadata.update(_type="playlist", entries=[])
    with pytest.raises(ValueError):
        hosted.fetch(url, tmp_path)


def test_caption_languages_follow_audio_and_ignore_translations():
    from yt_dlp import YoutubeDL

    srt = "1\n00:00:01,000 --> 00:00:01,800\nTest"
    en = {"ext": "srt", "data": srt}
    ta = {"ext": "vtt", "data": "WEBVTT\n\n00:01.000 --> 00:02.000\nTest\n"}
    info = {
        "subtitles": {"en": [en]},
        "automatic_captions": {
            "ta-orig": [ta],
            "hi": [{"ext": "vtt", "url": "https://example.org/watch?lang=ta&tlang=hi"}],
        },
    }
    with YoutubeDL({"quiet": True}) as ydl:
        alternate = hosted.find_captions(ydl, info, "hi")
        assert alternate.language == "ta" and not alternate.matches
        assert hosted.find_captions(ydl, info, "und").language == "ta"
        assert hosted.find_captions(ydl, info, "ta").source == "automatic"
        info["requested_formats"] = [{"acodec": "none"}, {"acodec": "aac", "language": "en-US"}]
        assert hosted.find_captions(ydl, info, "und").language == "en"
        assert hosted.find_captions(ydl, info, "ta").language == "ta"
        info["requested_formats"][-1]["language"] = "te"
        assert not hosted.find_captions(ydl, info, "und").matches
        assert not hosted.find_captions(ydl, {"subtitles": {"en": [en], "ta": [ta]}}, "und").matches


def test_rolling_auto_captions_keep_timing_and_skip_repeated_line():
    from indexer.media.hosted_subtitles import to_srt
    from indexer.media.subtitles import parse

    vtt = """WEBVTT
Kind: captions
Language: ta

00:00:01.000 --> 00:00:02.000 align:start position:0%
வணக்கம்<00:00:01.200><c> உலகம்</c>

00:00:02.000 --> 00:00:03.500
வணக்கம் உலகம்
அடுத்த வரி
"""
    data = to_srt(vtt.encode(), "vtt", automatic=True)
    assert list(parse(data.decode())) == [(1000, 2000, "வணக்கம் உலகம்"), (2000, 3500, "அடுத்த வரி")]


def test_bad_captions_do_not_break_video_or_contact_private_hosts(monkeypatch):
    from yt_dlp import YoutubeDL
    from yt_dlp.networking.exceptions import TransportError

    requests = []

    def fail(self, request):
        requests.append(request.url)
        raise TransportError("unavailable")

    monkeypatch.setattr(YoutubeDL, "urlopen", fail)
    info = {
        "subtitles": {
            "en": [
                {"ext": "srt", "url": "http://127.0.0.1/subtitle.srt"},
                {"ext": "srt", "url": "https://example.org/missing.srt"},
                {"ext": "vtt", "data": "WEBVTT\n\ninvalid"},
                {"ext": "srt", "data": "1\n00:00:00,000 --> 00:00:01,000\n" + "x" * 4_194_304},
            ]
        }
    }
    with YoutubeDL({"quiet": True}) as ydl:
        assert hosted.find_captions(ydl, info, "en") is None
        assert requests == ["https://example.org/missing.srt"]


async def test_child_disallows_non_public_dns_result_and_aborts(tmp_path):
    async def connected():
        return False

    # A dotted alternative representation resolves to loopback. The child must
    # reject it without making a connection or forwarding extractor diagnostics.
    with pytest.raises(ValueError, match="Video unavailable"):
        await hosted.download("http://127.1/test.mp4?private", tmp_path, connected)
    assert not list(tmp_path.iterdir())

    async def cancelled():
        return True

    with pytest.raises(ConnectionAbortedError):
        await hosted.download("https://example.org/", tmp_path, cancelled)


@pytest.fixture
def local_owner(tmp_path, monkeypatch):
    asyncio.run(seed())
    monkeypatch.setattr(settings, "auth_mode", "local")
    monkeypatch.setattr(settings, "object_backend", "local")
    monkeypatch.setattr(settings, "media_root", tmp_path / "objects")
    monkeypatch.setattr(settings, "local_retrieval", False)
    client = TestClient(create_app(), client=("127.0.0.1", 9999))
    session = (
        client.post("/api/v1/local/session", headers={"X-Indexer": "1"}).raise_for_status().json()
    )
    root = "/api/v1/libraries/" + session["memberships"][0]["id"]
    return client, root, session["csrf"]


def test_link_failures_recheck_authority_and_remove_staging(local_owner, monkeypatch):
    client, root, csrf = local_owner
    client.headers.update({"X-CSRF": csrf, "Idempotency-Key": uuid4().hex})
    assert client.get(root + "/capabilities").json()["link_import"]
    url = "https://example.org/watch?secret=abc"

    def send():
        return client.post(root + "/uploads/link", json={"url": url})

    monkeypatch.setattr(settings, "auth_mode", "fixture")
    assert send().status_code == 404
    monkeypatch.setattr(settings, "auth_mode", "local")
    for problem, status in [(hosted.TooLarge, 413), (ValueError, 422), (TimeoutError, 504)]:

        async def fail(url, folder, disconnected, *, language, exc=problem):
            (folder / "video.part").write_bytes(b"partial")
            raise exc(url)

        monkeypatch.setattr(hosted, "download", fail)
        response = send()
        assert response.status_code == status and "secret" not in response.text
        assert not list(settings.media_root.iterdir())

    async def sign_out(url, folder, disconnected, *, language):
        movie, _ = make(folder)
        client.post("/api/v1/session/logout").raise_for_status()
        return movie, "Expired"

    monkeypatch.setattr(hosted, "download", sign_out)
    assert send().status_code == 401
    assert not list(settings.media_root.iterdir())


def test_link_to_review_search_playback_and_deletion(local_owner, monkeypatch):
    client, root, csrf = local_owner
    key = uuid4().hex
    calls = []

    async def download(url, folder, disconnected, *, language):
        assert language is None
        calls.append(url)
        movie, _ = make(folder)
        return movie, "Lantern from the web"

    monkeypatch.setattr(hosted, "download", download)
    phrase = uuid4().hex
    body = {
        "url": "https://youtu.be/abcdefghijk?token=private",
        "language": "en",
        "subtitle": "1\n00:00:04,000 --> 00:00:05,300\n" + phrase,
    }

    def send(**updates):
        return client.post(
            root + "/uploads/link", json={**body, **updates}, headers={"Idempotency-Key": key}
        )

    assert send().status_code == 403
    client.headers["X-CSRF"] = csrf
    assert send(url="http://[::1]/").status_code == 422
    assert not calls
    response = send()
    assert response.status_code == 201 and "private" not in response.text
    result = response.json()
    assert result["title"] == "Lantern from the web" and result["state"] == "restricted"
    assert result["subtitle_source"] == "uploaded" and result["subtitle_language"] == "en"
    assert send().json() == result
    assert send(language="hi").status_code == 409
    assert send(url="https://example.org/video.mp4").status_code == 409
    assert calls == [body["url"]]
    video = root + "/videos/" + result["video_id"]
    assert client.get(video + "/playback").status_code == 404

    pending = client.get(root + "/intake").json()["items"]
    assert any(r["id"] == result["video_id"] and not r["job_id"] for r in pending)
    review = (
        client.post(
            video + "/review",
            json={
                "decision": "reviewed_local_nonpersonal",
                "expected_revision": 0,
            },
            headers={"Idempotency-Key": uuid4().hex},
        )
        .raise_for_status()
        .json()
    )

    async def run():
        job = await claim("test-link", UUID(review["job_id"]))
        assert job.stage == "subtitle"
        await index(job)

    asyncio.run(run())
    assert client.get(video + "/playback").raise_for_status().json()["duration_ms"] == 14000
    hits = client.post(root + "/search", json={"query": '"' + phrase + '"'}).raise_for_status()
    assert hits.json()["items"][0]["video_id"] == result["video_id"]
    assert client.delete(video).status_code == 204
    assert client.get(video + "/playback").status_code == 404


@pytest.mark.parametrize(
    "track,choice,whisper",
    [
        ("ta", None, False),
        ("ta", True, True),
        ("en", None, True),
        ("en", False, False),
        (None, None, True),
    ],
)
def test_link_audio_uses_matching_host_captions_or_whisper(
    local_owner, monkeypatch, track, choice, whisper
):
    from indexer.api.routes import uploads
    from indexer.worker.stages import index as stages

    client, root, csrf = local_owner
    client.headers.update({"X-CSRF": csrf, "Idempotency-Key": uuid4().hex})
    phrase = uuid4().hex

    async def download(url, folder, disconnected, *, language):
        assert language == "ta"
        movie, _ = make(folder)
        target = folder / "with-audio.mp4"
        await asyncio.to_thread(
            subprocess.run,
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(movie),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=14",
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                str(target),
            ],
            check=True,
            timeout=20,
        )
        if track:
            (folder / "captions.meta").write_text(
                f"automatic {track} {int(track == 'ta')}", encoding="ascii"
            )
            cues = ["1\n00:00:04,000 --> 00:00:05,300\nSite " + phrase]
            cues.extend(
                f"{i - 4}\n00:00:{i:02},000 --> 00:00:{i:02},500\nLater" for i in range(6, 14)
            )
            (folder / "captions.srt").write_bytes("\n\n".join(cues).encode())
        return target, "Hosted fixture"

    def recognize(target, language, duration):
        assert whisper and language == "ta"
        return language, [(4000, 5300, "Speech " + phrase)]

    monkeypatch.setattr(hosted, "download", download)
    monkeypatch.setattr(uploads, "speech_enabled", lambda: whisper)
    monkeypatch.setattr(stages, "recognize", recognize)
    body = {"url": "https://example.org/video", "language": "ta"}
    result = client.post(root + "/uploads/link", json=body).raise_for_status().json()
    assert result["subtitle_source"] == ("automatic" if track else None)
    assert result["subtitle_language"] == track
    assert client.post(root + "/uploads/link", json=body).json() == result
    video = root + "/videos/" + result["video_id"]
    assert client.get(video + "/playback").status_code == 404
    captions = video + "/source-captions"
    if track:
        sample = client.get(captions).raise_for_status().json()
        assert len(sample["items"]) == 8
        assert sample["preview"] and sample["prefer_whisper"] == (track != "ta")
        assert sample["items"][0]["text"] == "Site " + phrase
        assert sample["has_audio"] and sample["language"] == track
        other = next(
            m
            for m in client.get("/api/v1/session").json()["memberships"]
            if not root.endswith(m["id"])
        )
        assert (
            client.get(captions.replace(root, "/api/v1/libraries/" + other["id"])).status_code
            == 404
        )
    approved = (
        client.post(
            video + "/review",
            json={
                "decision": "reviewed_local_nonpersonal",
                "expected_revision": 0,
                "use_whisper": choice,
            },
            headers={"Idempotency-Key": uuid4().hex},
        )
        .raise_for_status()
        .json()
    )

    async def run():
        job = await claim("test-caption", UUID(approved["job_id"]))
        assert job.stage == ("transcribe" if whisper else "subtitle")
        await index(job)

    asyncio.run(run())
    primary = client.get(video + "/window").raise_for_status().json()["items"][0]
    assert primary["text"] == ("Speech " if whisper else "Site ") + phrase
    assert primary["language"] == ("ta" if whisper else track)
    manifest = client.get(video + "/playback").raise_for_status().json()
    if track and whisper:
        assert manifest["alternate_language"] == track
        secondary = client.get(captions).raise_for_status().json()
        assert len(secondary["items"]) == 9
        assert not secondary["preview"] and secondary["items"][0]["text"] == "Site " + phrase
    else:
        assert not manifest.get("alternate_language")
    hits = (
        client.post(
            root + "/search", json={"query": '"' + phrase + '"', "language": primary["language"]}
        )
        .raise_for_status()
        .json()
    )
    assert hits["items"][0]["video_id"] == result["video_id"]
    assert client.delete(video).status_code == 204
    assert client.get(captions).status_code == 404
