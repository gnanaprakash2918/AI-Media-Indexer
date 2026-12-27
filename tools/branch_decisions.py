"""Map older route signatures to the local workflow or a documented gap.

These are manual review notes about user workflows, not API compatibility claims.
"""

import re

# Specific exceptions precede the broader family decisions.
EXCEPTIONS = (
    (
        "Workspace",
        r"^DELETE /library$",
        "related",
        "Remove one owned recording by ID on the dashboard. The earlier handler removed one recording by path",
    ),
    (
        "Jobs",
        r"^DELETE /jobs/",
        "partial",
        "Cancel a job or remove its owned recording and associated jobs. A cancelled job retains its history",
    ),
    (
        "Identity",
        r"^DELETE /identities/",
        "related",
        "Remove a reviewed face group label within a recording. Earlier handler cleared a face cluster name",
    ),
    (
        "Player",
        r"/media/summary$",
        "related",
        "Use the recording ID for an extractive summary with corrected transcript citations",
    ),
    (
        "Automation",
        r"/ask/stream$",
        "related",
        "POST search with accurate mode and event-stream progress. No question in the URL",
    ),
    (
        "Retrieval",
        r"/stream$",
        "related",
        "POST search accepts text/event-stream for progress, early captions and final results",
    ),
    (
        "Player",
        r"/sprites",
        "related",
        "Current playback permission gates WebVTT and on-demand four by four JPEG sheets",
    ),
    (
        "Editing",
        r"/redact|/inpaint",
        "partial",
        "Reviewed silent clips up to five seconds. Fixed rectangle with black fill or edge interpolation, no tracking or generative model",
    ),
    (
        "Workspace",
        r"^PATCH /libraries",
        "partial",
        "Local owner can rename a library. Biometric approvals remain separate",
    ),
    (
        "Operations",
        r"/system/info",
        "partial",
        "Library evidence and queue gauges. Host GPU and cluster telemetry remain separate",
    ),
    (
        "Operations",
        r"/settings|/config/system",
        "partial",
        "Local preferences, model setup and health. No arbitrary host configuration writes",
    ),
    (
        "Providers",
        r"/grounding/trigger",
        "partial",
        "Accurate search triggers bounded visual checks. No arbitrary source paths",
    ),
    (
        "Automation",
        r"/libraries/[^/]+/agent/query$",
        "related",
        "Library-scoped Ask AI query under the versioned router. Older response formats differ",
    ),
    (
        "Automation",
        r"/agent/status$",
        "partial",
        "Settings shows providers. MCP lists read-only tools. No general agent registry",
    ),
    (
        "Automation",
        r"/agent/chat$|/search/agentic$",
        "partial",
        "Local Ask AI with bounded evidence retrieval and follow-up controls. No open-ended agent runtime",
    ),
    (
        "Automation",
        r"/ask$",
        "partial",
        "Ask returns grounded local evidence. No remote agent loop",
    ),
    (
        "Editing",
        r"/events.*(merge|split)",
        "partial",
        "Split at the playhead or merge adjacent navigation events within one chapter. Original observations are retained",
    ),
    ("Editing", r"/transcripts/", "related", "Correct subtitle and review revision history"),
    (
        "Editing",
        r"/exports",
        "partial",
        "Reviewed text export and separate silent region clips. No general project export",
    ),
    (
        "Identity",
        r"^DELETE /(faces|voices)/cluster/",
        "related",
        "Remove one selected face or voice group and its label history",
    ),
    (
        "Identity",
        r"^DELETE /(faces|voices)/",
        "partial",
        "Detach a track and remove its group. Original media and separate masks remain",
    ),
    (
        "Identity",
        r"/main$",
        "related",
        "Choose or reset a face photo or isolated voice preview in the group. No change to the matching model",
    ),
    (
        "Identity",
        r"^DELETE ",
        "open",
        "No cross-recording biometric erasure endpoint",
    ),
    (
        "Identity",
        r"link-speaker|/enrich|/identify",
        "open",
        "No inferred person identity, external enrichment or verified speaker identity",
    ),
    (
        "Identity",
        r"thumbnails",
        "partial",
        "Use face detections and playable voice clips within the source",
    ),
    (
        "Identity",
        r"identities|entities",
        "partial",
        "Search named tracks within one source. No cross-recording identity registry",
    ),
    ("Import", r"/scan", "partial", "Choose a folder in Ingest media. No unattended server crawl"),
    ("Jobs", r"^DELETE ", "open", "Cancelling work retains its record"),
    ("Jobs", r"^POST /\{video_id\}", "partial", "Pause, resume and cancel individual jobs"),
    ("Links", r"sequence", "related", "Search a pair of timed events using Sequence"),
    ("Operations", r"/stats$", "partial", "Index coverage in Settings counts reviewed evidence"),
    ("Operations", r"/health|/ready", "related", "Health and readiness probes"),
    (
        "Operations",
        r"^GET /settings",
        "related",
        "Settings includes local preferences and provider status",
    ),
    (
        "Operations",
        r"^GET /config|/system/info|/system/telemetry",
        "partial",
        "Local capabilities, index counts and jobs. No host control panel",
    ),
    ("Operations", r"browse", "partial", "Use a browser file or folder picker"),
    ("Player", r"subtitles", "related", "Timed SRT and VTT through reviewed transcript export"),
    ("Player", r"^DELETE ", "related", "Remove recording from the dashboard"),
    ("Player", r"^POST ", "related", "Use Ingest media for reviewed uploads"),
    (
        "Player",
        r"timeline|events|assets|keyframes?",
        "partial",
        "Player tracks and frame stepping. Event and asset conventions differ",
    ),
    (
        "Providers",
        r"siglip|bge-m3",
        "partial",
        "In-process local encoder workflow. No separate public encoder service",
    ),
    (
        "Relevance",
        r"eval-queries",
        "partial",
        "Local reviewer examples with encrypted storage and renewed access checks",
    ),
    (
        "Retrieval",
        r"advanced|granular|explainable",
        "partial",
        "Channel details, constrained searches and exact time support",
    ),
    (
        "Workspace",
        r"^POST |^PATCH |^DELETE ",
        "open",
        "Library administration beyond the configured owner workspace",
    ),
)

DEFAULTS = {
    "Automation": ("open", "No general cloud agent runtime"),
    "Editing": ("open", "No general media editor"),
    "Governance": ("partial", "Privacy shows the current reviewer's export activity only"),
    "Identity": (
        "partial",
        "Faces & voices supports local comparison, grouping, renaming and search within a recording",
    ),
    "Import": ("related", "Ingest media, subtitle sidecars and local speech jobs"),
    "Jobs": ("related", "Jobs and per-job controls"),
    "Links": ("partial", "Evidence graph with timing links only. No social inference"),
    "Monitoring": (
        "excluded",
        "Continuous monitoring and re-identification outside the local review profile",
    ),
    "Operations": ("open", "No general remote reconfiguration or pruning"),
    "Player": ("related", "Recording list, playback, previews and bounded clips"),
    "Providers": ("open", "No separate CLAP encoder service or approved CLAP weights"),
    "Relevance": (
        "partial",
        "Clip ratings by channel and opt-in evaluation labels. No automatic learning",
    ),
    "Retrieval": ("related", "Search, saved scopes, multimodal ranking and named clips"),
    "Tracking": ("partial", "Player overlays and Tracking & masks support short reviewed clips"),
    "Workspace": ("related", "Dashboard and local library"),
}


def decision(route, family, baseline, candidate=False):
    if baseline:
        return "in baseline", "Present on origin/main at audit time"
    if candidate:
        return (
            "added",
            "Present on complete-revamp after integration. See branch-comparison.md for limits",
        )
    for category, pattern, state, description in EXCEPTIONS:
        if category == family and re.search(pattern, route):
            return state, description
    return DEFAULTS.get(family, ("unreviewed", "Review new route"))
