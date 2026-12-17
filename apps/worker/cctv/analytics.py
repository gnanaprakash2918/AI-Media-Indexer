from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from packages.core.db import CCTVRuleEvent

_FILENAME_TS_RE = re.compile(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})[T_\-\s](\d{2})[:-]?(\d{2})[:-]?(\d{2})")
_CAM_RE = re.compile(r"(cam(?:era)?[-_]?\d+)", re.IGNORECASE)
_PLATE_RE = re.compile(r"\b[A-Z]{2}[-\s]?\d{1,2}[-\s]?[A-Z]{1,3}[-\s]?\d{3,4}\b")


@dataclass(frozen=True, slots=True)
class CCTVTrackPoint:
    track_id: str
    label: str
    frame_ms: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class CCTVRuleAlert:
    rule_type: str
    track_id: str
    start_ms: int
    end_ms: int
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


def parse_wall_clock_and_camera(
    filename: str,
    *,
    ocr_clocks: Sequence[str] = (),
) -> tuple[datetime | None, str]:
    """Derive camera ID and wall-clock origin from filename or OCR clock readings."""
    cam_match = _CAM_RE.search(filename or "")
    camera_id = cam_match.group(1).lower() if cam_match else "cam_01"

    m = _FILENAME_TS_RE.search(filename or "")
    if m:
        y, mo, d, h, mi, s = (int(g) for g in m.groups())
        return datetime(y, mo, d, h, mi, s, tzinfo=UTC), camera_id

    for raw in ocr_clocks:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S"):
            try:
                return datetime.strptime(raw.split(".")[0], fmt).replace(tzinfo=UTC), camera_id
            except ValueError:
                continue
    return None, camera_id


def _segments_intersect(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    def _ccw(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
        return (p3[1] - p1[1]) * (p2[0] - p1[0]) - (p2[1] - p1[1]) * (p3[0] - p1[0])

    def _on_seg(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> bool:
        return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])

    d1 = _ccw(b1, b2, a1)
    d2 = _ccw(b1, b2, a2)
    d3 = _ccw(a1, a2, b1)
    d4 = _ccw(a1, a2, b2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    if d1 == 0 and _on_seg(b1, a1, b2):
        return True
    if d2 == 0 and _on_seg(b1, a2, b2):
        return True
    if d3 == 0 and _on_seg(a1, b1, a2):
        return True
    if d4 == 0 and _on_seg(a1, b2, a2):
        return True
    return False


def evaluate_cctv_rules(
    points: Sequence[CCTVTrackPoint],
    rules_cfg: dict[str, Any],
) -> list[CCTVRuleAlert]:
    """Evaluate loitering, line-crossing, and stationary left-object rules."""
    by_track: dict[str, list[CCTVTrackPoint]] = defaultdict(list)
    for pt in points:
        by_track[pt.track_id].append(pt)

    loiter_s = float(rules_cfg.get("loitering_seconds", 15.0))
    zone = rules_cfg.get("loitering_zone") or {"x1": 0.15, "y1": 0.15, "x2": 0.85, "y2": 0.85}
    lines = rules_cfg.get("line_crossing_lines") or []
    left_obj_s = float(rules_cfg.get("left_object_seconds", 20.0))

    alerts: list[CCTVRuleAlert] = []
    for track_id, pts in by_track.items():
        pts.sort(key=lambda p: p.frame_ms)
        label = pts[0].label

        # 1. Loitering inside ROI
        if label == "person":
            in_start: int | None = None
            last_in = 0
            for p in pts:
                cx = 0.5 * (p.x1 + p.x2)
                cy = 0.5 * (p.y1 + p.y2)
                inside = zone["x1"] <= cx <= zone["x2"] and zone["y1"] <= cy <= zone["y2"]
                if inside:
                    if in_start is None:
                        in_start = p.frame_ms
                    last_in = p.frame_ms
                elif in_start is not None:
                    if (last_in - in_start) >= loiter_s * 1000:
                        alerts.append(
                            CCTVRuleAlert(
                                rule_type="loitering",
                                track_id=track_id,
                                start_ms=in_start,
                                end_ms=max(in_start + 1, last_in),
                                metadata={"duration_s": round((last_in - in_start) / 1000.0, 2)},
                            )
                        )
                    in_start = None
            if in_start is not None and (last_in - in_start) >= loiter_s * 1000:
                alerts.append(
                    CCTVRuleAlert(
                        rule_type="loitering",
                        track_id=track_id,
                        start_ms=in_start,
                        end_ms=max(in_start + 1, last_in),
                        metadata={"duration_s": round((last_in - in_start) / 1000.0, 2)},
                    )
                )

        # 2. Line crossing
        for prev, curr in zip(pts[:-1], pts[1:], strict=True):
            c1 = (0.5 * (prev.x1 + prev.x2), 0.5 * (prev.y1 + prev.y2))
            c2 = (0.5 * (curr.x1 + curr.x2), 0.5 * (curr.y1 + curr.y2))
            for line in lines:
                p1 = tuple(line["p1"])
                p2 = tuple(line["p2"])
                if _segments_intersect(c1, c2, (p1[0], p1[1]), (p2[0], p2[1])):
                    alerts.append(
                        CCTVRuleAlert(
                            rule_type="line_crossing",
                            track_id=track_id,
                            start_ms=prev.frame_ms,
                            end_ms=max(prev.frame_ms + 1, curr.frame_ms),
                            metadata={"line": line.get("name", "gate"), "label": label},
                        )
                    )

        # 3. Stationary left-object detection
        if label not in {"person", "car", "truck", "bus"} and len(pts) >= 2:
            c_first = (0.5 * (pts[0].x1 + pts[0].x2), 0.5 * (pts[0].y1 + pts[0].y2))
            c_last = (0.5 * (pts[-1].x1 + pts[-1].x2), 0.5 * (pts[-1].y1 + pts[-1].y2))
            disp = ((c_last[0] - c_first[0]) ** 2 + (c_last[1] - c_first[1]) ** 2) ** 0.5
            dur = pts[-1].frame_ms - pts[0].frame_ms
            if disp < 0.03 and dur >= left_obj_s * 1000:
                alerts.append(
                    CCTVRuleAlert(
                        rule_type="left_object",
                        track_id=track_id,
                        start_ms=pts[0].frame_ms,
                        end_ms=pts[-1].frame_ms,
                        metadata={"label": label, "duration_s": round(dur / 1000.0, 2)},
                    )
                )

    return alerts


def extract_license_plates(ocr_text: str) -> list[str]:
    """Extract candidate license plates from OCR text."""
    return sorted({m.group(0).strip() for m in _PLATE_RE.finditer((ocr_text or "").upper())})


async def prune_expired_cctv(session: AsyncSession, *, retention_days: int = 30) -> int:
    """Delete CCTV rule events older than retention_days."""
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    res = await session.execute(
        delete(CCTVRuleEvent).where(CCTVRuleEvent.created_at < cutoff)
    )
    return res.rowcount or 0
