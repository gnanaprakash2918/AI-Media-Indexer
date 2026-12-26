# Search relevance on generated controls

26 December 2026 · baseline `1e91615` · search changes through `b2f2e3d`

## Caption retrieval

The [first set of 22 requests](../tests/test_p22_relevance.py) exposed errors that informed the implementation. The [second set](../tests/test_p34_relevance.py) uses 16 different requests written after the search changes were committed. Both sets are synthetic. Each has a designated current observation ID, an earlier distractor, 135 repeated distractor cues and an edited cue. We compared the same test harness against both revisions on local PostgreSQL 17. A returned excerpt only earns credit if its ID is correct and it has the corresponding citation.

| Fast transcript search | First before | First after | Top five before | Top five after |
|---|---:|---:|---:|---:|
| Development, models disabled | 10/22 | 22/22 | 14/22 | 22/22 |
| Second set, models disabled | 4/16 | 16/16 | 9/16 | 16/16 |
| Development, local reranker enabled | 13/22 | 22/22 | 14/22 | 22/22 |

Across the two non-overlapping sets without models, mean reciprocal rank at five rose from 0.487 to 1.000. An absent ID gets zero. Of eight requests with no valid match, one returned a false match before and zero did afterward. The baseline treated C++ as C and returned C# material. The exact-quote controls retain case, punctuation, spaces and original Unicode code points.

The installed MiniLM cross-encoder scored candidates on 11 of 22 requests before and 14 afterward. Two runs gave identical ranks. The application bypasses this English model for incompatible inputs, including non-ASCII queries. The multilingual examples check text retrieval and normalization. They cannot measure semantic accuracy across a language.

### Why the order changed

- [Topic extraction](../src/indexer/search/parse.py) recognizes a small set of anonymous English requests for spoken terms. It retains the original topic, including codes, punctuation and scripts. An unquoted question produces candidates without a generated answer. Named speakers, quotes and simultaneous conditions follow their existing checks.
- [Caption matching](../src/indexer/search/cues.py) grades whole captions, adjacent words, scattered words and substring suggestions before truncation. The grades 1, 0.75, 0.5 and 0.25 are ranking inputs. They do not estimate a probability. Comparisons use NFKC for unquoted terms. The returned excerpt always comes from the current authorized text.
- [Search](../src/indexer/api/routes/search.py) lets up to 100 eligible term matches compete in multimodal fusion, including when the requested display limit is one. A matching frame inside the 41st otherwise tied caption now contributes to a joint result. The one-result page still has one direct caption and one citation. The exhaustive transcript check counts all 136 matches before returning its best hit.
- [Fusion](../src/indexer/search/fuse.py) counts a single contribution for a caption found by both semantic and keyword retrieval. It keeps the greater weighted contribution. [Reranking](../src/indexer/search/rerank.py) also uses the lexical grade for direct caption searches.

## Scene and speech in conflict

The [model comparison](../tests/search_models.py) creates four one-second shots of colored shapes. The supplied caption at each shot describes the same shape in a different color, two shots away. For example, the red circle is visible at 0 seconds and mentioned at 2 seconds. Four subjects are queried six ways. Plain color and shape requests are treated as visual by design. This is a preference a user can override by selecting transcripts or explicitly asking for speech.

The test uses FFmpeg, installed SigLIP 2, BGE-M3 and MiniLM models and a rolled-back fixture on Windows with an RTX 4060 Laptop GPU. It calls Fast search directly and scores the first fused result by recording and scene. It excludes HTTP, browser rendering and optional image-verifier calls. This test uses supplied captions, with no speech recognition or action recognition.

| Request for each of four subjects | First before | First after |
|---|---:|---:|
| Color and shape alone | 0/4 | 4/4 |
| Show me … | 4/4 | 4/4 |
| Visible … | 4/4 | 4/4 |
| Talking about … | 4/4 | 4/4 |
| Where did they mention …? | 4/4 | 4/4 |
| The transcript mentions … | 4/4 | 4/4 |
| **Total** | **20/24** | **24/24** |

The first four misses originally returned the correct image second. The local model revisions were SigLIP 2 `dedd1e35`, BGE-M3 `76a60339` and MiniLM `233902d2`. All 24 requests reuse the same four scenes. They are correlated observations.

[Visual intent](../src/indexer/search/intent.py) recognizes common color and pattern descriptions and additional actions. For a more specific scene request, a class-only detection gets less weight when the overlapping frame compares poorly with the best frame for that query. A class label or a mention cannot confirm the action. In three separate tests with injected frame scores, a parked bicycle initially outranked the intended scene in all three. The intended scene now leads all three, still marked as a suggestion.

## Cost and limits

The following local measurements used 12,000 generated captions with successive edits on every hundredth cue. The database statistics were refreshed in the isolated fixture. Times are medians of four calls after one warmup, baseline first, for the transcript handler without neural scoring. This is a small sample.

| Query type | Before (ms) | After (ms) |
|---|---:|---:|
| Exact quote in edited text | 36.52 | 36.15 |
| Token and number | 70.09 | 82.89 |
| No hit | 84.46 | 97.60 |
| Frequent two-word phrase | 113.01 | 180.48 |

The extra work buys phrase ordering before a small page is returned. The initial frequent-phrase implementation took 340.72 ms. Skipping normalization for ASCII rows and recognizing space-delimited phrases before tokenization reduced that cost. The 257-row test was unexpectedly slow in two combined runs. One measured 78 seconds and a later repeat took 0.68 seconds. Isolated runs took 1.38 seconds before and 1.27 seconds after. Query plans showed repeated nested scans on sparse fixture statistics. The cause of the largest outlier remains unconfirmed. Production tail latency needs separate measurement.

These controls test specific distinctions. For example, the preferred result for “red fox” has adjacent words across punctuation in a caption about a fox-shaped kite. This tests phrase order. It provides no evidence for the presence of an animal. A fully matching caption can still state something false, an unsegmented script can yield only a partial-word match, and a color word can be part of a name. English request patterns are deliberately narrow. There is no universal quality estimate or production acceptance claim. No media was reindexed, no model was downloaded, and no policy, schema or stored index changed.

## Repeat the comparison

Use an isolated local fixture database migrated to head. The tests create synthetic data inside rolled-back transactions. Use a disposable PowerShell session for the environment settings. Run from the repository root. The optional model comparison requires FFmpeg and the three installed local models. It fails when they are unavailable.

```powershell
uv run python -m pytest -q -s tests/test_p22_relevance.py tests/test_p34_relevance.py
$env:LOCAL_RETRIEVAL = "true"
uv run python -m pytest -q -s tests/search_models.py
```

To compare with the original search implementation, run these commands in the same shell. The first two tests intentionally fail on the baseline and print the ranks and false matches. A zero in a rank list means the expected ID was absent. The model probes report their ranks separately.

```powershell
$dir = Join-Path $PWD ".local/compare-$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $dir | Out-Null
git archive --format=tar --output="$dir/base.tar" 1e91615 src
tar -xf "$dir/base.tar" -C $dir
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = "$dir/src;$PWD"
    uv run python -c "import indexer; print(indexer.__file__)"
    uv run python -m pytest -s -q tests/test_p22_relevance.py::test_first_caption_relevance tests/test_p34_relevance.py
    uv run python -m pytest -s -q tests/search_models.py
} finally {
    $env:PYTHONPATH = $previous
}
```

See [the evaluation protocol](evaluation.md) for the recording-disjoint, human-reviewed comparison still needed for release.
