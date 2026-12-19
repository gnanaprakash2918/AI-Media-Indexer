from dataclasses import dataclass
from fractions import Fraction
from itertools import product


def ceiling_tick(ms, num=1001, den=30000):
    return -((-ms * den) // (1000 * num))


def check_clock():
    duration = 120 * 3600 * 1000
    for interval, expected in [(5000, 86400), (60000, 7200), (600000, 720)]:
        count = 0
        for t in range(0, duration, interval):
            tick = ceiling_tick(t)
            assert (tick - 1) * 1001 * 1000 < t * 30000 <= tick * 1001 * 1000
            count += 1
        assert count == expected
    assert ceiling_tick(1005, 1, 25) == 26
    assert (610 * 16000 * 2, 120 * 3600 * 16000 * 2) == (19520000, 13824000000)


@dataclass(frozen=True)
class Row:
    key: str
    video: str
    segment: str
    channel: str
    start: int
    end: int
    text: str


rows = [
    Row("a0", "talk-1", "s0", "asr", 360000125, 360001425, "Mira Vale works for Cedar Labs."),
    Row("b0", "talk-1", "s0", "image", 360000125, 360001425, "presentation"),
    Row("a1", "talk-2", "s1", "asr", 4000, 5300, "மீரா introduces Blue Lantern."),
    Row("b1", "talk-2", "s1", "image", 4000, 5300, "presentation"),
    Row("b2", "talk-1", "s2", "image", 4000, 5300, "presentation"),
    Row("a2", "talk-1", "s2", "asr", 5300, 5800, "Blue Lantern"),
    Row("o1", "talk-2", "s3", "ocr", 3500, 3900, "GO"),
]


def oracle(sound_end=5300, alarm=None, uncertainty=0, visible=True):
    reviews = {("a1", "spoke"): "p1"}
    if visible:
        reviews["b1", "seen"] = "p1"
    groups = {c: [r for r in rows if r.channel == c] for c in ("ocr", "asr", "image")}
    assert sum(map(len, groups.values())) == 7
    assert len({(r.video, r.segment) for r in rows}) == 4
    unknown = False
    answers = []
    for o, a, b in product(groups["ocr"], groups["asr"], groups["image"]):
        if not (o.video == a.video == b.video):
            continue
        if o.text != "GO" or "Blue Lantern" not in a.text:
            continue
        if max(a.start, b.start) >= min(a.end, b.end):
            continue
        gap = a.start - o.end
        lo, hi = gap - uncertainty, gap + uncertainty
        if hi < 100 or lo > 250:
            continue
        if alarm and max(o.start, alarm[0]) < min(a.end, alarm[1]):
            continue
        if lo < 100 or hi > 250 or sound_end < a.end or o.start < 3500:
            unknown = True
            continue
        identities = [reviews.get((a.key, "spoke")), reviews.get((b.key, "seen"))]
        if None in identities:
            unknown = True
            continue
        if identities != ["p1", "p1"]:
            continue
        score = (Fraction(9, 10) + Fraction(7, 10) + 0) / 3
        answers.append((a.video, a.segment, a.start, a.end, score))
    return answers or ("unknown" if unknown else "no_match")


if __name__ == "__main__":
    check_clock()
    expected = [("talk-2", "s1", 4000, 5300, Fraction(8, 15))]
    assert oracle() == expected
    assert oracle(alarm=(3800, 3801)) == "no_match"
    assert oracle(alarm=(5300, 5400)) == expected
    assert oracle(sound_end=5299) == "unknown"
    assert oracle(uncertainty=1) == "unknown"
    assert oracle(visible=False) == "unknown"
    print("PASS: 120-hour clock, 7 records, 4 segments, 1 grounded hit")
