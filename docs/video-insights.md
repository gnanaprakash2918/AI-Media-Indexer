# Video insights

Open a recording and expand **Video insights** below the player. The panel loads only on demand. Existing corrected captions and committed analyses are enough. Nothing is sent to Azure, and reading a report does not schedule new analysis.

1. Choose **Topics** for an overview. The title comes from indexed words. Longer sections include a clickable excerpt from a real cue or screen observation.
2. Choose **Keywords**, **Repeated phrases**, **Possible mentions** or a track category. Each group shows the number of observations. The mint strip marks their positions. Select a time range to pause and seek to its exact start. **Previous moment** and **Next moment** jump between distinct start times. The paged list keeps simultaneous observations separate.
3. Type into **Find in insights** to search all visible evidence in the loaded range. Clearing the field returns to the chosen category. Use **All observations** to examine individual records in time order.
4. For a large recording, choose **Shorter range** and page through neighboring ranges. The report counts only the part of an interval that falls in the range. A long observation can appear in both neighboring reports with the same ID and its original times.
5. From a full recording, an eligible reviewer can choose **Preview insights export**. Review the whole report before approving. Filters on the display do not limit the file. Look in **Privacy → View export history** for the preview and approval.

## What transfers from Azure AI Video Indexer

Microsoft describes [grouped, time-based insights](https://learn.microsoft.com/en-us/azure/azure-video-indexer/insights-overview) and [finding the exact matching moment](https://learn.microsoft.com/en-us/azure/azure-video-indexer/video-indexer-search). The table separates existing indexing capabilities from the local review tools added here.

| Reference workflow | Local implementation | Limits |
| --- | --- | --- |
| [Keywords](https://learn.microsoft.com/en-us/azure/azure-video-indexer/keywords-insight) | Group corrected primary transcript and OCR words, plus repeated two- and three-word phrases. Rank by number of distinct intervals, covered time, then first appearance. | A repeated word in one cue counts once. Phrases stay inside a single observation. The common-word filter favors English. |
| [Topics](https://learn.microsoft.com/en-us/azure/azure-video-indexer/topics-inference-insight) | Segment timed text using silence and changes in vocabulary. Show a source excerpt containing the title and all contributing intervals. | Local lexical heuristics can split one discussion or combine different ones. No external topic taxonomy or generated claims. |
| [Named entities](https://learn.microsoft.com/en-us/azure/azure-video-indexer/named-entities-insight) | Suggest possible mentions such as capitalized names, codes, hashtags, handles, dates and amounts from visible text. | Pattern matches need review. They cannot verify a brand, location or identity. A mention never labels a face or speaker. |
| [Audio events](https://learn.microsoft.com/en-us/azure/azure-video-indexer/audio-effects-detection-insight), speakers and language | Group available sound and voice fragments and caption language tags. Show total covered time and share of the selected range. | Language tags reflect the indexed captions. Speaker tracks stay separate even when names coincide. No automatic translation or speaker attribution from faces. |
| [Visual analysis](https://learn.microsoft.com/en-us/azure/azure-video-indexer/insights-overview) | Reuse screen text, object, face and scene tracks next to the existing timeline, samples and search. | Only currently authorized tracks with committed jobs are eligible. Missing analyses require separate approval and indexing. Unobserved frames and undetected events remain gaps. |
| [Insights download](https://learn.microsoft.com/en-us/azure/azure-video-indexer/try-vi-web-portal-quickstart) | Add a reviewed JSON snapshot to the existing caption and citation downloads. | The [local schema](../apps/web/openapi.json) uses integer milliseconds. It is specific to this application. |

The broader [Azure product](https://learn.microsoft.com/en-us/azure/azure-video-indexer/video-indexer-overview) also offers capabilities outside this work. Cloud ingestion, hosted widgets, custom model training, content moderation, sentiment classification and live cloud analysis remain separate projects. The local implementation requires no Azure account.

## Reading a report

`GET /api/v1/libraries/{library_id}/videos/{video_id}/insights` accepts optional `start_ms` and `end_ms`. The start is inclusive and the end is exclusive. Results refer to a single visible source revision and generation. Corrected primary captions follow search and playback permissions. Optional tracks additionally require a local reviewer, media ownership, appropriate stream, current whole-recording approval for the purpose and committed analysis. Uncertain tracks are excluded.

- `observations` lists original timed evidence in chronological order. Each item has a UUID and source kind. Caption versions, language, track IDs and confidence are included where available.
- `groups[].instances` and `sections[].instances` are zero-based indexes into that array. `sections[].representative` points to the actual excerpt. A section can span a gap between observations.
- `covered_ms` is the duration of the union of the group's intervals inside the request. Two overlapping detections keep both timestamps and count the overlap once. Percentages for different groups can overlap.
- `limited_suggestions` indicates that a keyword, phrase or mention list exceeded 80 suggestions. The full observation list remains searchable. A successful response never silently cuts off the observation list. The report returns HTTP 413 if it exceeds 20,000 observations, 2 MiB of source text or 150,000 word and phrase candidates.
- `snapshot` binds the displayed content, time range, generation, revision and permission epoch to a preview. The reviewer posts `{"format":"insights"}` to the existing video exports endpoint. The client checks the preview against the displayed report. Delivery recomputes current permissions and content, enforces the five-minute expiry and consumes the grant once. The full JSON file is capped at 8 MiB. It can contain sensitive text and labels. It contains no source media or embeddings. A local download cannot be recalled.

## Verification

Run `uv run python -m tools.verify P20`, `uv run python -m tools.verify P29` and `uv run python -m tools.verify P33` in an isolated fixture environment with the P07 browser recording. Tests cover repeated and overlapping intervals, corrected multilingual text, stale and unauthorized data, browser seeking and export replay. The narrow-screen test simulates a dense report. These fixtures do not measure recognition quality on an actual library.

A local scale check used 20,000 generated English cues, each 800 ms long and one second apart, with two shared words and one distinct code. All 20,000 instances of the shared phrase survived. One run took 1.93 seconds for grouping and 84 ms for JSON serialization and the snapshot digest. This measures the analyzer in memory only. Database reads, HTTP delivery and browser rendering add time. Production latency and accuracy still need representative recordings and independently reviewed timestamps.
