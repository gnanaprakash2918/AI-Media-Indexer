# Internal candidate handoff

From a clean Git checkout follow [setup](../README.md), [verification](operations.md) and [local model setup](models.md). Build local images from the repository root.

```sh
docker build -f infra/api.Dockerfile -t indexer-candidate-api:local .
docker build -f infra/worker.Dockerfile -t indexer-candidate-worker:local .
docker build -f infra/web.Dockerfile -t indexer-candidate-web:local .
uv run python -m tools.release
```

The archive under .local/releases contains committed source, tests, migrations, sample settings, model references and receipts. MANIFEST.json lists the Git revision, SHA-256 file hashes, three locally inspected image IDs, dependency inventories, schema 017, processors and open gates. Keep its printed checksum with the handoff. Image IDs describe the builds on this workstation. Registry publication and distribution of weights are separate decisions. Package installation uses the public dependency registries.

## Promotion remains blocked

The release Compose file is a template for isolated qualification with real secrets. Its non-fixture profile will fail readiness without approved providers. Do not expose it or use the development credentials. Have a second operator reproduce P07 and the [rehearsal](release-candidate.md) under the same frozen revisions. Check every BUILD.md gate. Require explicit signed approval including the scopes, devices, languages and baseline.

After authorization start with one test library only. Check denial enforcement, per-stage backlog, missing coverage, error rate, p99 latency, quality, resource use and citation accuracy against the locked reference. Stop on any privacy leak, wrong source, lost core, skipped critical check or error-budget breach. Freeze intake and delivery, isolate artifacts and retain audit records. Roll application and projection pointers back to a compatible verified generation. Reapply the latest denials and verify withheld media, citation boundaries and cancellation before reopening. Never roll back current access policy or a destructive schema change. Do not expand traffic automatically.
