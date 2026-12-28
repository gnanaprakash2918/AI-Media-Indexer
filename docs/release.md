# Internal candidate handoff

Run each phase check against the source you intend to record. Verification fingerprints the inputs before and after the checks. The checkpoint command rejects missing or stale fingerprints. Rerun the affected phase after changing any input, including an uncommitted source file. Generated receipts and progress updates are excluded.

When a change affects an already reviewed phase, set `rerun_required` to `true` on its row in `docs/progress.json`. Run that phase again and review it with `tools.checkpoint`. A verified checkpoint clears the flag. The candidate manifest lists phases that still require verification under `requires_verification`.

The packager checks all 40 rows against the latest entry in each committed receipt. Each needs a verified heading, no blockers, a matching input digest and the complete ordered command list for the current local gate, with successful checks. Historical phases may have different digests. A missing, conflicting or superseded record keeps the archive at `candidate`. Reviewers still need to identify changes to shared code that affect earlier phases and verify the live acceptance evidence.

From a clean Git checkout follow [setup](../README.md), [verification](operations.md) and [local model setup](models.md). Build local images from the repository root.

```sh
docker build -f infra/api.Dockerfile -t indexer-candidate-api:local .
docker build -f infra/worker.Dockerfile -t indexer-candidate-worker:local .
docker build -f infra/web.Dockerfile -t indexer-candidate-web:local .
uv run python -m tools.release
```

For [link previews](motion.md#link-previews), add `--build-arg VITE_PUBLIC_ORIGIN=https://studio.example.org` to the web build before the final dot. Substitute the public origin of the deployment. Check that an unauthenticated request to `/studio-card.png` returns the 1200 × 630 studio image. The default local build keeps image links relative to the site root.

The archive under `.local/releases` contains committed source, tests, migrations, sample settings, model references and receipts. `MANIFEST.json` lists the Git revision, file checksums, three locally inspected image IDs, dependency inventories, the current Alembic head, processors and open gates. Keep the printed archive checksum with the handoff.

To preserve an earlier local build, replace `:local` in all three build commands with the same unused tag and run `uv run python -m tools.release --image-tag TAG` using that tag. Local image IDs document the workstation inventory. Verify image provenance independently before promotion. Package installation uses the public dependency registries.

### Image and cache size

Use BuildKit for the three Dockerfiles. The API and worker share the locked Python dependency layer. The installer and source tree are mounted during the build. The installed package runs from `/app/.venv`. The worker keeps FFmpeg and ffprobe. Debian package indexes and the web builder's npm download cache use temporary mounts.

Run `docker system df -v` to distinguish shared layers, unique image bytes, build cache and volumes. Adding the displayed sizes of image tags double-counts shared layers. On Docker Desktop, space released inside the Linux disk can be reused by Docker even when the Windows disk file keeps its previous size. Leave database and object volumes intact.

## Promotion remains blocked

The release Compose file is a template for isolated qualification with real secrets. Its non-fixture profile will fail readiness without approved providers. Do not expose it or use the development credentials. Have a second operator reproduce P07 and the [rehearsal](release-candidate.md) under the same frozen revisions. Check every BUILD.md gate. Require explicit signed approval including the scopes, devices, languages and baseline.

After authorization start with one test library only. Check denial enforcement, per-stage backlog, missing coverage, error rate, p99 latency, quality, resource use and citation accuracy against the locked reference. Stop on any privacy leak, wrong source, lost core, skipped critical check or error-budget breach. Freeze intake and delivery, isolate artifacts and retain audit records. Roll application and projection pointers back to a compatible verified generation. Reapply the latest denials and verify withheld media, citation boundaries and cancellation before reopening. Never roll back current access policy or a destructive schema change. Do not expand traffic automatically.
