"""Keep possible context around a detection gap separate from direct face evidence."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from heapq import nsmallest
from statistics import quantiles

from sqlalchemy import func, select

from indexer.db import tables as t
from indexer.db.scope import within
from indexer.providers import clips
from indexer.providers.prompts.scene_v1 import Intent
from indexer.search import track_labels
from indexer.search.intent import SCREEN, SOUND, SPEECH, media_intent
from indexer.search.track_queries import approved_pages, fragments, recordings

MAX_GAP_MS = 500
MAX_CONTEXT_MS = 3000
MAX_SEPARATE_MS = 2000
REPEAT_MS = 1000


def leading_sequences(ticks, frames):
    """Find sustained scene matches leading into a repeated face observation.

    Work backwards from each new appearance. A high score at an unrelated
    earlier instant cannot bridge a hole in the sequence. Return an interior
    sample for preview with the first supporting frame as the playback start.
    """
    ordered = sorted(frames)
    times = [at for at, _ in ordered]
    for i in range(len(ticks) - 1):
        anchor = ticks[i]
        previous = ticks[i - 1] if i else -1
        if ticks[i + 1] - anchor > REPEAT_MS or (i and anchor - previous <= REPEAT_MS):
            continue
        end = start = bisect_left(times, anchor)
        lower = previous + 1
        right = anchor
        while start and times[start - 1] >= max(lower, right - REPEAT_MS):
            start -= 1
            right = times[start]
        if end - start < 3 or times[end - 1] - right < REPEAT_MS:
            continue
        at, score = max(ordered[start + 1 : end - 1], key=lambda row: row[1])
        yield right, at, score, anchor


def ticks(points):
    return sorted({pts * num * 1000 // den for pts, num, den in points})


def bracket(left, right, at):
    """Different measured labels on opposite sides, never an interpolated box."""
    i, j = bisect_left(left, at + 1), bisect_left(right, at)
    return i > 0 and j < len(right) and 0 < right[j] - left[i - 1] <= MAX_GAP_MS


def separate(left, right, at, peaks):
    """Require repeated observations on each side and multiple strong interior frames."""
    i, j = bisect_right(left, at), bisect_left(right, at)
    if i < 2 or j + 1 >= len(right):
        return None
    before, after = left[i - 1], right[j]
    if not before < at < after or after - before > MAX_SEPARATE_MS:
        return None
    if before - left[i - 2] > REPEAT_MS or right[j + 1] - after > REPEAT_MS:
        return None
    if bisect_left(peaks, after) - bisect_right(peaks, before) < 2:
        return None
    return before, after


def strong_frames(frames):
    """Keep the upper tail relative to this query and recording, including ties."""
    positive = [(at, score) for at, score in frames if score > 0]
    if len(positive) <= 5:
        return positive
    low, center, high = quantiles((s for _, s in positive), method="inclusive")
    cutoff = center + (high - low)
    return [(at, score) for at, score in positive if score >= cutoff]


def scene_samples(times, peak, duration, budget):
    """Map clip IDs to an ordered set of indexed frames. Always show the peak."""

    def distance(window):
        return abs(sum(window) - 2 * peak)

    spans = nsmallest(budget, clips.windows(duration), key=distance)
    if not spans or peak not in times:
        return []
    samples: list[tuple[int, int, int]] = []
    for span in sorted(spans):
        start, end = span
        candidates = times[bisect_left(times, start) : bisect_left(times, end)]
        if not candidates:
            continue
        at = peak if span == spans[0] else min(candidates, key=lambda t: abs(sum(span) - 2 * t))
        if samples and at <= samples[-1][2]:
            if at != peak:
                continue
            samples.pop()
        samples.append((start, end, at))
    groups = []
    for start, end, at in samples:
        rows = times[bisect_left(times, start) : bisect_left(times, end)]
        ticks = sorted({rows[len(rows) // 4], at, rows[3 * len(rows) // 4]})
        groups.append((start, end, ticks))
    return groups


class Nearby:
    def __init__(self, decision=None, model=None, subject=None, *, planned=False):
        self.planned = planned
        self.subject = subject
        self.decision = decision
        self.kind = decision.kind if decision else None
        self.model = model
        self.description = ""
        self.frames: dict = {}
        self.times: dict = {}
        self.names: tuple[str, ...] = ()
        self.generation = None

    @property
    def single_channel(self):
        """Only a validated, unnamed plan can narrow All media to one source."""
        if not self.decision or self.subject:
            return None
        focus = media_intent("", self.decision).focus
        return {SCREEN: "ocr", SOUND: "sound", SPEECH: "subtitle"}.get(focus)

    @property
    def routing(self):
        """Keep a failed natural-language plan neutral on every retrieval pass."""
        if self.planned and self.decision is None:
            return Intent(kind="other")
        return self.decision

    def __call__(self, generation, person, events, sources):
        """Reuse original frame scores before truncation. Never score a rewritten prompt here."""
        self.frames.clear()
        self.times.clear()
        self.generation = generation
        self.description = ("two people " if person.pair else "a person ") + person.visual
        self.names = tuple(name.lower() for name in person.pair or (person.label,))
        shared: dict = defaultdict(set)
        if person.pair:
            for event in events:
                shared[event["video_id"]].update(event["observed"])
        for video, _, _, _, frames, _ in sources:
            self.times[video] = sorted(at for at, _ in frames)
            leaders = strong_frames(frames)
            if not person.pair:
                strong = [(at, score) for at, score in leaders if score > 0]
                if len(strong) >= 3:
                    self.frames[video] = strong
                continue
            times = sorted(shared[video])
            if not times:
                continue
            # Keep high-ranking frames even where occlusion interrupts joint
            # detections. The second pass checks the two labels independently.
            for at, score in leaders:
                if score <= 0 or at in shared[video]:
                    continue
                i = bisect_left(times, at)
                anchor = min(times[max(0, i - 1) : i + 1], key=lambda tick: abs(tick - at))
                self.frames.setdefault(video, []).append((at, score, anchor))

    async def review(self, db, user):
        """Re-read active labels and observations under current permissions after inference."""
        k, f, d = t.tracks.c, t.fragments.c, t.detections.c
        sources = recordings(user, "face").where(t.sources.c.id.in_(self.frames))
        found = []
        async for page in approved_pages(db, user, sources, "face"):
            # Resolve review corrections once per fragment, before joining
            # the larger observation table.
            tracks = (
                fragments(
                    user,
                    "face",
                    [
                        k.revision_id.in_([row.id for row in page]),
                        func.lower(k.label).in_(self.names),
                        k.state != "uncertain",
                        k.label != track_labels.original(user),
                    ],
                )
                .with_only_columns(
                    k.revision_id,
                    k.label.label("name"),
                    f.start_ms,
                    f.end_ms,
                    f.id,
                    maintain_column_froms=True,
                )
                .cte()
                .prefix_with("MATERIALIZED")
            )
            frag = tracks.c
            query = (
                select(frag.revision_id, frag.name, frag.start_ms, frag.end_ms, d.pts, d.box["tb"])
                .join_from(tracks, t.detections, d.fragment_id == frag.id)
                .where(within(t.detections, user), d.status == "observed", d["class"] == "face")
            )
            samples: dict = defaultdict(set)
            labels = {}
            for rev, name, start, end, pts, tb in await db.execute(query):
                if not tb or len(tb) != 2 or not all(isinstance(n, int) and n > 0 for n in tb):
                    continue
                at = pts * tb[0] * 1000 // tb[1]
                if start <= at < end:
                    key = rev, name.lower()
                    samples[key].add((pts, *tb))
                    labels[key] = name
            for source in page:
                frames = self.frames[source.video_id]
                if len(self.names) == 1:
                    key = source.id, self.names[0]
                    measured = ticks(samples[key])
                    for start, at, score, anchor in leading_sequences(measured, frames):
                        if 0 <= start < at < anchor < source.duration_ms:
                            found.append(
                                {
                                    "video_id": source.video_id,
                                    "title": source.title,
                                    "start_ms": start,
                                    "end_ms": min(source.duration_ms, anchor + REPEAT_MS),
                                    "frame_ms": at,
                                    "score": score,
                                    "observations": [{"label": labels[key], "at": anchor}],
                                }
                            )
                    continue
                a, b = (samples[source.id, name] for name in self.names)
                shared = set(ticks(a & b))
                if not shared:
                    continue
                left, right = ticks(a), ticks(b)
                names = [labels[source.id, name] for name in self.names]
                peaks = sorted({at for at, _, _ in frames if 0 <= at < source.duration_ms})
                for at, score, anchor in frames:
                    if anchor not in shared or at in shared or not 0 <= at < source.duration_ms:
                        continue
                    hit = {
                        "video_id": source.video_id,
                        "title": source.title,
                        "frame_ms": at,
                        "score": score,
                    }
                    if abs(anchor - at) <= MAX_CONTEXT_MS and (
                        bracket(left, right, at) or bracket(right, left, at)
                    ):
                        found.append(
                            dict(
                                hit,
                                start_ms=min(at, anchor),
                                end_ms=min(source.duration_ms, max(at, anchor) + 500),
                                shared_ms=anchor,
                            )
                        )
                        continue
                    for first, second, (one, two) in (
                        (left, right, names),
                        (right, left, names[::-1]),
                    ):
                        if times := separate(first, second, at, peaks):
                            before, after = times
                            found.append(
                                dict(
                                    hit,
                                    start_ms=max(0, before - REPEAT_MS),
                                    end_ms=min(source.duration_ms, after + MAX_SEPARATE_MS),
                                    observations=[
                                        {"label": one, "at": before},
                                        {"label": two, "at": after},
                                    ],
                                )
                            )
                            break
        selected: list[dict] = []
        for hit in sorted(found, key=lambda h: -h["score"]):
            if any(
                h["video_id"] == hit["video_id"]
                and h["start_ms"] < hit["end_ms"]
                and hit["start_ms"] < h["end_ms"]
                for h in selected
            ):
                continue
            selected.append(hit)
            if len(selected) == 15:
                break
        return selected
