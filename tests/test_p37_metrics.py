async def test_library_metrics_exclude_unowned_jobs_and_hide_labels(search_catalog):
    from sqlalchemy import func

    from indexer.api.routes.metrics import metrics
    from indexer.db import tables as t

    db, user, scope, _, _videos, revisions = search_catalog
    await db.execute(
        t.jobs.insert(),
        [
            dict(
                **scope,
                revision_id=revision,
                work_key=str(revision),
                stage="private-stage",
                input_version="1",
                state="ready",
            )
            for revision in revisions[:2]
        ],
    )
    assert (await metrics("json", user, db))["jobs_ready"] == 0
    await db.execute(
        t.uploads.insert().values(
            **scope,
            revision_id=revisions[0],
            principal_id=user["principal_id"],
            kind="media",
            name_display="hidden",
            language="und",
            size=42,
            part_size=42,
            expires_at=func.now(),
            state="complete",
        )
    )
    values = await metrics("json", user, db)
    assert values["jobs_ready"] == values["index_recordings"] == 1
    assert values["queue_age_seconds"] >= 0
    txt = (await metrics("prometheus", user, db)).body.decode()
    assert (
        "indexer_jobs_ready 1\n" in txt
        and "private-stage" not in txt
        and str(revisions[0]) not in txt
    )
