"""Request-local BM25 over current, reviewed subtitle cues."""

from collections import Counter, defaultdict
from heapq import heappush, heappushpop, nlargest
from math import log1p

from sqlalchemy import and_, func, select

from indexer.search.agent import STOP
from indexer.search.evidence import WORD, identifiers, normalized

K1, B = 1.2, 0.75
# ASCII subset of evidence.WORD for counting cues skipped by PostgreSQL.
ASCII_WORD = r"[a-zA-Z0-9]+([-._:/][a-zA-Z0-9]+)*[+#%]*"


def saturation(count, relative_length):
    return count * (K1 + 1) / (count + K1 * (1 - B + B * relative_length))


class CaptionBM25:
    """Collect exact scope statistics without retaining every matching caption.

    Final BM25 is exact within a bounded candidate pool. Keep candidates per term
    and across terms so late rare words survive even before IDFs are known.
    """

    def __init__(self, query: str, limit: int | None = 100):
        text = normalized(query)
        self.required = identifiers(text)
        self.terms = set(WORD.findall(text)) - STOP
        self.limit = limit
        self.total = self.length = 0
        self.df: Counter[str] = Counter()
        self.pools: dict[str, list] = defaultdict(list)

    async def prefilter(self, db, query):
        """Reduce transport on the text-only fallback. Dense scoring needs every row."""
        rows = query.order_by(None).subquery()
        text = rows.c.text.collate("C")
        # Case folding and normalization can create new matches. Always send
        # non-ASCII text to the Unicode tokenizer, even for an ASCII query.
        skip = and_(
            func.octet_length(text) == func.length(text),
            *(
                func.strpos(func.lower(text), term) == 0
                for term in sorted(self.terms)
                if term.isascii()
            ),
        )
        length = func.regexp_count(text, ASCII_WORD)
        totals = select(func.count().filter(text.op("~")("[a-zA-Z0-9]")), func.sum(length)).where(
            skip
        )
        count, words = (await db.execute(totals)).one()
        self.total += count
        self.length += words or 0
        return select(rows).where(~skip).order_by(rows.c.revision_id, rows.c.start_ms, rows.c.id)

    def add(self, video, title, duration, cues):
        for cue in cues:
            words = WORD.findall(normalized(cue.text or ""))
            if not words:
                continue
            self.total += 1
            self.length += len(words)
            tf = Counter(word for word in words if word in self.terms)
            if not tf:
                continue
            self.df.update(tf.keys())
            if self.required and not self.required.issubset(tf):
                continue
            candidate = (video, title, duration, cue, len(words), tf)
            if self.limit is None:
                # Paged library search must keep every matching occurrence.
                self.pools[""].append((0.0, -self.total, candidate))
                continue
            # Approximate length normalization only for pruning. The scoring
            # pass uses the actual mean cue length of this authorized scope.
            scores = {term: saturation(n, len(words) / 16) for term, n in tf.items()}
            if len(tf) > 1:
                scores[""] = sum(scores.values())
            for term, score in scores.items():
                pool = self.pools[term]
                entry = score, -self.total, candidate
                if len(pool) < self.limit:
                    heappush(pool, entry)
                else:
                    heappushpop(pool, entry)

    def finish(self):
        if not self.pools:
            return []
        mean = self.length / self.total
        idf = {term: log1p((self.total - df + 0.5) / (df + 0.5)) for term, df in self.df.items()}
        pool = {i: c for entries in self.pools.values() for _, i, c in entries}
        ranked = (
            (sum(idf[t] * saturation(n, length / mean) for t, n in tf.items()), i)
            for i, (_, _, _, _, length, tf) in pool.items()
        )
        hits = []
        for score, i in nlargest(self.limit or len(pool), ranked):
            video, title, duration, cue, _, _ = pool[i]
            hits.append(
                {
                    "video_id": video,
                    "title": title,
                    "duration_ms": duration,
                    "id": cue.id,
                    "start_ms": cue.start_ms,
                    "end_ms": cue.end_ms,
                    "language": cue.language,
                    "excerpt": cue.text,
                    "score": score,
                    "bm25": True,
                }
            )
        return hits
