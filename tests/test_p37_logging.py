import asyncio
import io
import json
import logging
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from indexer.api.main import create_app
from indexer.db.session import settings
from indexer.telemetry import configured, emit, record, scope, stats
from indexer.telemetry.output import LOGGER, console_format


def config(**changes):
    return settings.model_copy(
        update={
            "indexer_log_dir": None,
            "indexer_log_format": "json",
            "indexer_log_level": "DEBUG",
            **changes,
        }
    )


def lines(output):
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def test_redaction_and_output_isolation(tmp_path, capsys):
    secret = "private transcript\n\x1b[31m"
    job, attempt = uuid4(), uuid4()
    with (
        configured("worker", config(indexer_log_dir=tmp_path)),
        scope(job_id=job, attempt_id=attempt, stage="transcribe"),
    ):
        emit(
            "job.measured",
            count=35,
            position=4200,
            total=6000,
            unit="cues",
            query=secret,
            source=secret,
            request_id=secret,
            prompt=secret,
            principal_id=uuid4(),
            operation=secret,
            reason=secret,
            frames=float("inf"),
        )
        emit("provider.failed", logging.ERROR, error=ValueError(secret), provider="speech")
        emit(secret, logging.CRITICAL)
        LOGGER.warning(secret)
    raw = capsys.readouterr().out
    assert "private" not in raw and "\x1b" not in raw
    (file,) = tmp_path.glob("worker-*.jsonl")
    assert raw == file.read_text()
    measured, error, ignored = lines(raw)
    assert ignored["event"] == "unstructured"
    assert error["level"] == "ERROR" and error["error"] == "ValueError"
    assert measured["attempt_id"] == str(attempt) and measured["job_id"] == str(job)
    assert measured["unit"] == "cues" and measured["stage"] == "transcribe"
    assert (
        not {"frames", "reason", "principal_id", "operation", "query", "prompt", "source"}
        & measured.keys()
    )
    assert record(stage=[], status=True, attempt=-1, operation=secret) == {}


def test_color_policy(monkeypatch, capsys):
    monkeypatch.delenv("NO_COLOR", raising=False)
    with configured("worker", config(indexer_log_color="always", indexer_log_format="auto")):
        emit("service.ready", workers=2)
        emit("job.failed", logging.ERROR)
    text = capsys.readouterr().out
    assert "\x1b[32m" in text and "\x1b[31m" in text and "Worker ready" in text
    monkeypatch.setenv("NO_COLOR", "1")
    with configured("api", config(indexer_log_color="always", indexer_log_format="console")):
        emit("http.complete", status=200)
    assert "\x1b" not in capsys.readouterr().out
    assert console_format(
        "api", config(indexer_log_format="auto", indexer_log_color="auto"), io.StringIO()
    ).structured


def test_minimum_level_and_restoration(capsys):
    old = LOGGER.handlers, LOGGER.level, LOGGER.propagate
    for _ in range(2):
        with configured("worker", config(indexer_log_level="WARNING", indexer_log_color="always")):
            emit("job.claimed", logging.DEBUG)
            emit("job.started")
            emit("job.retry", logging.WARNING)
            emit("service.failed", logging.CRITICAL)
        assert (LOGGER.handlers, LOGGER.level, LOGGER.propagate) == old
    raw = capsys.readouterr().out
    assert "\x1b" not in raw
    assert [e["level"] for e in lines(raw)] == ["WARNING", "CRITICAL"] * 2


async def test_parallel_context_cleanup_and_thread_handoff(capsys):
    keys = [uuid4() for _ in range(6)]

    async def one(key, i):
        with scope(job_id=key, stage="ocr") as counters:
            counters.db_queries = i
            await asyncio.sleep(0)
            await asyncio.to_thread(emit, "job.started", **stats.get().summary())

    with configured("worker", config()):
        await asyncio.gather(*(one(key, i) for i, key in enumerate(keys, 1)))
        emit("service.stopping")
    rows = lines(capsys.readouterr().out)
    assert {e["job_id"]: e["db_queries"] for e in rows[:-1]} == {
        str(k): i for i, k in enumerate(keys, 1)
    }
    assert "job_id" not in rows[-1] and stats.get() is None


def test_api_error_route_readiness_and_unknown_path(monkeypatch, capsys):
    monkeypatch.setattr(settings, "indexer_log_level", "DEBUG")
    monkeypatch.setattr(settings, "indexer_log_format", "json")
    monkeypatch.setattr(settings, "indexer_log_dir", None)
    app = create_app()

    @app.post("/failure/{key}")
    async def broken(key: str):
        raise ValueError("secret " + key)

    access = logging.getLogger("uvicorn.access")
    previous = access.disabled
    with TestClient(app) as client:
        assert access.disabled
        ok = client.get("/health/live?secret=private")
        failed = client.post("/failure/private", json={"query": "secret"})
        missing = client.get("/does-not-exist/secret")
        assert failed.status_code == 500 and "secret" not in failed.text
    assert previous == access.disabled
    raw = capsys.readouterr().out
    assert "secret" not in raw and "private" not in raw
    completed = {
        r["request_id"]: r for r in lines(raw) if r["event"] in ("http.complete", "http.failed")
    }
    assert len(completed) == 3
    for response, level in [(ok, "DEBUG"), (failed, "ERROR"), (missing, "WARNING")]:
        row = completed[response.headers["X-Request-ID"]]
        assert row["status"] == response.status_code and row["level"] == level
        assert row["elapsed_ms"] >= 0 and row["bytes_sent"] == len(response.content)
        assert response.headers["Cache-Control"] == "no-store"
    assert completed[ok.headers["X-Request-ID"]]["operation"] == "api.main.health"


async def test_worker_retry_correlates_attempt_and_omits_exception_payload(monkeypatch, capsys):
    from indexer.worker import __main__ as worker

    async def dispatch(job, *, database):
        raise RuntimeError("secret filepath and prompt")

    async def failure(job, transient):
        assert transient
        return 2.125

    monkeypatch.setattr(worker, "dispatch", dispatch)
    monkeypatch.setattr(worker, "failure", failure)
    job = SimpleNamespace(id=uuid4(), attempt_id=uuid4(), token=2, stage="face")
    with configured("worker", config()):
        await worker.execute(job)
    raw = capsys.readouterr().out
    assert "secret" not in raw
    started, retry = lines(raw)
    assert retry["event"] == "job.retry" and retry["delay_ms"] == 2125
    assert started["attempt_id"] == retry["attempt_id"] == str(job.attempt_id)
    assert retry["stage"] == "face" and retry["attempt"] == 2 and retry["level"] == "WARNING"


@pytest.mark.parametrize(
    "name",
    [
        "object",
        "face",
        "voice",
        "sound",
        "scene",
        "ocr",
        "mask",
        "reindex",
        "playback",
        "frames",
        "embeddings",
    ],
)
def test_known_stages(name):
    assert record(stage=name) == {"stage": name}


def test_database_uuid_subclasses_survive_validation():
    from asyncpg.pgproto.pgproto import UUID as DatabaseUUID

    key = DatabaseUUID(str(uuid4()))
    assert record(job_id=key, attempt_id=key, generation_id=key) == {
        "job_id": str(key),
        "attempt_id": str(key),
        "generation_id": str(key),
    }


async def test_queue_to_receipt_uses_same_database_ids(capsys):
    from sqlalchemy import select

    from indexer.db import tables as t
    from indexer.db.session import engine
    from indexer.worker.__main__ import execute
    from indexer.worker.scheduler import claim, enqueue
    from tools.seed import identity, seed

    await seed()
    user = {"library_id": identity("Studio"), "tenant_id": identity("tenantStudio")}
    request = uuid4()
    with configured("api", config()), scope(request_id=request):
        async with engine.begin() as db:
            epoch = await db.scalar(
                select(t.libraries.c.epoch).where(t.libraries.c.id == user["library_id"])
            )
            job_id = await enqueue(db, user, epoch, "fixture", "private-" + uuid4().hex)
    with configured("worker", config()):
        job = await claim("diagnostics-test", job_id)
        await execute(job)
    raw = capsys.readouterr().out
    assert "private-" not in raw
    events = {entry["event"]: entry for entry in lines(raw)}
    assert events["job.queued"]["request_id"] == str(request)
    for event in ["job.queued", "job.claimed", "job.started", "job.receipt", "job.committed"]:
        assert events[event]["job_id"] == str(job_id)
    for event in ["job.claimed", "job.started", "job.receipt", "job.committed"]:
        assert events[event]["attempt_id"] == str(job.attempt_id)
    assert events["job.committed"]["db_queries"] > 0


def test_log_file_failure_keeps_terminal_without_leaking_path(tmp_path, capsys):
    blocked = tmp_path / "private-filename"
    blocked.write_text("private")
    with configured("api", config(indexer_log_dir=blocked)):
        emit("service.ready")
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert [row["event"] for row in lines(raw)] == ["service.log_unavailable", "service.ready"]


def test_gateway_access_format_excludes_private_headers_and_paths():
    import re
    from pathlib import Path

    text = Path("infra/default.conf").read_text()
    template = text.split("log_format indexer escape=json")[1].split(";")[0]
    assert set(re.findall(r"\$\w+", template)) == {
        "$indexer_area",
        "$indexer_level",
        "$indexer_id",
        "$time_iso8601",
        "$status",
        "$request_time",
        "$body_bytes_sent",
    }


def test_database_cancellation_is_quiet_but_failures_are_visible(capsys):
    from indexer.telemetry.database import report_error

    with configured("worker", config()):
        for error in (asyncio.CancelledError("private"), RuntimeError("private SQL")):
            report_error(SimpleNamespace(original_exception=error))
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert [(row["event"], row["level"]) for row in lines(raw)] == [
        ("database.cancelled", "DEBUG"),
        ("database.failed", "ERROR"),
    ]


def test_fusion_summary_distinguishes_scanned_frames_and_returned_evidence(capsys):
    from indexer.telemetry import fusion_summary

    with configured("api", config()):
        fusion_summary(
            [
                {"matches": {"frame": {}, "sound": {}, "private": {"text": "secret"}}},
                {"matches": {"frame": {}, "transcript": {"text": "secret"}}},
            ],
            {"multilingual", "private"},
            frames=42,
            unindexed=1,
        )
    raw = capsys.readouterr().out
    assert "private" not in raw and "secret" not in raw
    (event,) = lines(raw)
    assert event["frames"] == 42 and event["results"] == 2
    assert event["unindexed"] == 1 and event["level"] == "WARNING"
    assert event["gaps"] == ["multilingual"]
    assert event["hits"] == {"frame": 2, "sound": 1, "transcript": 1}


def test_file_rotation_and_write_failure_are_bounded(tmp_path, monkeypatch, capsys):
    def disk_full(*_):
        raise OSError("private device path")

    with configured("worker", config(indexer_log_dir=tmp_path)):
        handler = LOGGER.handlers[-1]
        assert handler.maxBytes == 8 * 1024**2 and handler.backupCount == 3
        handler.maxBytes = 1
        for _ in range(6):
            emit("job.started")
        assert len(list(tmp_path.glob("worker-*"))) == 4
        monkeypatch.setattr(handler, "doRollover", disk_full)
        emit("job.receipt")
        emit("job.committed")
    output = capsys.readouterr()
    assert not output.err
    assert [r["event"] for r in lines(output.out)][-3:] == [
        "job.receipt",
        "service.log_unavailable",
        "job.committed",
    ]


def test_child_enqueue_identifies_the_parent_attempt_without_claiming_a_child(capsys):
    parent, attempt, child = uuid4(), uuid4(), uuid4()
    with (
        configured("worker", config()),
        scope(job_id=parent, stage="subtitle", attempt_id=attempt, attempt=2),
    ):
        emit("job.queued", job_id=child, stage="face")
        emit("job.receipt")
    queued, receipt = lines(capsys.readouterr().out)
    assert queued["job_id"] == str(child) and queued["stage"] == "face"
    assert queued["parent_job_id"] == str(parent)
    assert queued["parent_attempt_id"] == str(attempt)
    assert "attempt_id" not in queued and "attempt" not in queued
    assert receipt["job_id"] == str(parent) and receipt["attempt_id"] == str(attempt)
