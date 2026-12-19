# Incident handling

| Signal | First response | Check and owner |
| --- | --- | --- |
| Memory exhaustion | Pause admissions and reduce the worker batch cap. Preserve the pinned model. | Compute operator checks peak bytes and reconciles receipts before resuming. |
| Watermark stalls | Freeze publication and retain the permitted replay prefix. | Ingest operator verifies sequence continuity, review authority and gap status. |
| Missing model | Disable the affected capability and inspect the approved artifact digest. | Model owner replays a bounded sample using the same processor. |
| Projection mismatch | Block the pointer switch. Rebuild the damaged partition from approved evidence. | Search operator compares expected IDs and receipts. |
| Policy outage or exposure | Close protected reads and fence writers. Preserve only minimal incident metadata. | Privacy owner reconciles current denials and tests direct links before reopening. |
| Purge backlog | Keep affected sources withheld. Compare receipts with approved sink inventory. | Privacy owner confirms outstanding replicas and retention expiry. |
| Restore | Keep gateways closed, restore an isolated copy and replay the latest ledger. | Database operator checks revisions and observed denials. Release operator separately verifies projections and assets. |

Rollback uses an earlier compatible image and index pointer after rechecking current policy. A stale schema or an incomplete denial ledger keeps the gateway closed. Escalate unresolved ownership or missing evidence to the release operator.
