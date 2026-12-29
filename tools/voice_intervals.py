"""Diarizer timing shared by the isolated speech runtimes."""

# This bound is for acoustic input only. It never limits the published turn.
WESPEAKER_SAMPLE_MS = 30000
WESPEAKER_MIN_MS = 800
# A running average can slowly bridge incompatible speakers. A disagreement
# with the first clean turn vetoes a match, but cannot establish a new one.
MIN_ANCHOR_SIMILARITY = 0.35


def speech_intervals(spans):
    """Split each turn at cross-speaker overlap, retaining both sides of a duet."""
    ordered = sorted(spans, key=lambda row: row[0])
    output = []
    for start, end, speaker in ordered:
        cursor = start
        overlap_start = None
        for a, b, other in ordered:
            if a >= end:
                break
            if other == speaker or b <= cursor or b <= a:
                continue
            # Merge touching or nested interruptions before resuming the
            # clean turn. A gap is never added to the acoustic sample.
            if a > cursor:
                if overlap_start is not None:
                    output.append((overlap_start, cursor, speaker, True))
                    overlap_start = None
                output.append((cursor, a, speaker, False))
            if overlap_start is None:
                overlap_start = max(cursor, a)
            cursor = min(end, b)
            if cursor == end:
                break
        if overlap_start is not None:
            output.append((overlap_start, cursor, speaker, True))
        if cursor < end:
            output.append((cursor, end, speaker, False))
    return sorted(output, key=lambda row: row[0])
