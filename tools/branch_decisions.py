"""Map older route signatures to the local workflow or a documented gap.

These are manual review notes about user workflows, not API compatibility claims.
"""

import re

# Specific exceptions precede the broader family decisions.
EXCEPTIONS = (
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
        "Settings shows provider availability. No general agent tool registry",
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
    ("Editing", r"/exports", "partial", "Preview and download reviewed text only"),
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
    (
        "Player",
        r"sprites|hierarchy|summary|^PATCH ",
        "open",
        "Chapter navigation is available. No sprite service, automatic summary or general event editor",
    ),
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
    ("Relevance", r"eval-queries", "open", "Independent evaluation uses offline tests"),
    ("Retrieval", r"/stream", "open", "No streaming transport for search"),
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
    "Automation": ("open", "No A2A, MCP or cloud agent endpoints"),
    "Editing": ("open", "No general split, merge, inpainting or rendered redaction"),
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
    "Operations": ("open", "No general remote reconfiguration, pruning or metrics service"),
    "Player": ("related", "Recording list, playback, previews and bounded clips"),
    "Providers": ("open", "No council, separate CLAP service or grounding trigger"),
    "Relevance": ("partial", "Clip ratings by channel. No query retention or automatic learning"),
    "Retrieval": ("related", "Search, saved scopes, multimodal ranking and named clips"),
    "Tracking": ("partial", "Player overlays and Tracking & masks support short reviewed clips"),
    "Workspace": ("related", "Dashboard and local library"),
}


def decision(route, family, baseline):
    if baseline:
        return "in baseline", "Present in the pinned checkout"
    for category, pattern, state, description in EXCEPTIONS:
        if category == family and re.search(pattern, route):
            return state, description
    return DEFAULTS.get(family, ("unreviewed", "Review new route"))
