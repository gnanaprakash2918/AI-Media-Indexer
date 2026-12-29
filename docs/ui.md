# Finding your way around the local studio

Open [the studio](http://localhost:5173/). Local mode opens as a single owner. Choose the current library in the top bar. On narrow screens use the menu button to open navigation.

Back and Forward restore filters, tabs, the scroll position, paused playhead and in-progress selections within this workspace. When you return from a recording, **Back to search** restores the results you were browsing after checking access. Run the search again to include newly indexed recordings. The app keeps controls for the last 32 views and completed results for the four most recent search views in memory. Reloading, switching libraries, signing out or changing access clears them. Approval checkboxes always require a new review.

## Browse and resume recordings

Press Tab at the start of the workspace and activate **Skip to content** to move past navigation. Select **Grid view** or **List view** above the recordings to set the default for Dashboard and Ingest media. Back restores the previous page's layout. If browser storage is blocked, the controls still work for the current view.

Use **Filter by filename** to narrow the list or **Find moments** to search inside recordings. The dashboard totals reflect your filters. **Sort by** orders all matching recordings by name or duration before dividing them into pages. **Clear filter** keeps the sort order and returns focus to the filename field.

Repeated filenames have an identifier on the dashboard, in the delete confirmation and in the Settings coverage selector. Check that identifier before acting. **Can resume** appears when published recordings have recoverable stages. Its count is the number of recordings. Combine it with the filename and evidence filters, then choose the specific stage to resume or retry. Unpublished work stays under **Unfinished imports**.

## Show captions across tabs

Choose **CC Captions** in the top bar from any workspace tab. On a phone, look for **CC**. The main player, **Tracking & masks** and every **Clip preview** also have a captions button. Switching captions on or off keeps the playback position, face boxes and masks unchanged.

The preference syncs with **Settings → Show captions by default** and other open tabs in this browser. Captions use the recording’s indexed subtitles or transcript, including saved corrections. They appear only during timed cues. Turning captions off leaves the transcript and search excerpts visible.

## Browse a single recording

Open a video on **Dashboard** or choose a thumbnail in a tool. The outlined card identifies the current recording. Use the arrows or scroll horizontally to change recordings. Identically named files have different short IDs. In tools that can span the library, **All recordings** clears the selection.

- **Frames** opens the player, timeline and sampled frame strip when available. **Transcript** opens the player with the transcript alongside it.
- **Face clips** and **Voice clips** open the gallery or speaker table. The counts represent indexed clips. Several clips may belong to the same group.
- **Masks** opens tracking. **Scenes**, **Objects**, **Screen text** and **Sounds** open pages of matching clips. Objects here are model detections. Open a clip to play its interval and return to the list.
- **Find moments**, **Ask about video**, **Connections** and **Indexing** open the recording's search, question, graph and job views.

The selected recording travels in the URL. Back restores the earlier recording and page. A missing count means the count is unavailable. A zero means no indexed evidence of that type is visible to this session. Neither proves an event was absent. Choosing a recording does not start analysis or change the video. Ingest, privacy and application settings keep their library-wide scope.

## Choose what to index

In **Ingest media**, choose **Files** for a local recording or **Video link** for a [YouTube or other hosted recording](../RUN.md#index-a-youtube-video-or-another-hosted-recording). Finish or cancel any paused file transfer before switching sources. A download contacts the hosting site and saves a local copy. If the connection drops, retry with the same link and options. After a refresh, look under **Unfinished imports** for a completed download before starting again.

After **Start upload** or **Download video**, review the recording and the **Multimodal indexing** choices. **All available** selects installed analyses by default for single files and batches. Clear any checkboxes you want to exclude or select **Core only** for playback, available video frame embeddings and caption indexing. The core uses supplied SRT text when present, otherwise it transcribes speech when the audio stream and speech model are available. Sound classification and speaker separation still use the audio when you supply subtitles.

**Approve and index** authorizes the selected analyses for reviewed non-personal media. The server checks the actual streams. A silent video skips voice and sound jobs. Audio-only files skip scenes, objects, face tracking and on-screen text. If a selected provider disappears before approval, refresh the page and check Settings. A recording with audio requires the speech model or supplied subtitles.

The primary job prepares playback and publishes available frame and text indexes. After the primary job commits, open its **Multimodal indexing** section for the selected job count, status and links. Results become searchable as each job commits. Check **Settings → Index coverage** for published counts per recording. A completed detector can legitimately find no matches.

Existing recordings keep their current indexes after an update. Use **Reindex** in the library to rebuild the visual index with the improved sampling. Wait for it to finish before rerunning object or screen text analysis so those jobs can use the new samples.

For earlier recordings, **Tracking & masks** offers **Index objects**, **Index sounds**, **Index screen text** and **Detect scenes**. Run them on the applicable stream. Choose a target there for a SAM mask. **Faces & voices** offers face tracking and speaker separation. Rerunning a track analysis replaces its previous tracks. Review manually edited tracks before choosing to rebuild.

### Watch a recording finish

Open **Jobs** and expand a recording. Each video has a single row, including when its stages run at the same time. Counts refer to recordings on the current page. A recording can have active work and a stage that needs attention at the same time. Jobs without an authorized recording ID stay separate. Select a stage for its timeline or use the controls beside it. Superseded stages appear in **Previous runs**. Back takes you to the expanded recording.

Job progress updates in place. You can keep browsing search results or watching a clip while another recording finishes indexing. If the app misses job updates, it checks access and refreshes the live lists in the background.

After processing, the **Job summary** shows how long each recorded step took. **Total elapsed** runs from queuing after approval to the last selected analysis finishing. Upload and manual review happen before this clock starts. Parallel analyses share the same time scale and count once in the total. While analysis is pending or blocked, **Core elapsed** covers just the primary job. Open any analysis to see its individual steps and return with **View full job summary**.

On a retry the summary separates the initial queue wait and the time spent on earlier attempts and waits from the final attempt. Older jobs may combine steps, omit timings or undercount publication time. Frame and clip totals describe the current index. Later rebuilds have separate timings.

The overview counts completed stages. Stages can take different amounts of time, so this count cannot predict time remaining. The core job shows playback preparation, transcription, caption embedding and frame indexing as applicable. A measured bar shows the most recent sample time or encoded cue count. A moving bar means the provider is working but has no current position to report. Counts for long detector jobs refer to the current five-minute batch.

After the core index commits, selected analyses run in parallel. Each card shows the operation, elapsed time and output count once it commits. Select the card to pause, retry or cancel that individual job. A committed core job can still have pending or failed analyses. Two CPU slots are enabled by default. Set `INDEXER_CPU_WORKERS` to 1, 2 or 3 before starting the worker to adjust for memory and CPU capacity. GPU-heavy worker jobs share a separate serial queue per worker process.

## Search more than the transcript

On **Search**, press `/` to focus the active search field. In a text field, `/` types normally. Choosing an example fills the draft for editing. In the main query box, Shift+Enter adds a line and Enter runs the search. **Clear query** keeps the selected recording, mode and language.

In **All media** and **Scene + speech**, choose Fast or Accurate in **Mode**. Switching presets stops a running search and keeps the draft, recording and language. Press Enter to search again.

Opening **Search** from the sidebar restores your recent results for the same view without running the query again. If results have expired, the draft stays ready to submit. Press Enter or choose **Find moments** to fetch fresh results. **Run saved search** and **Find clips** explicitly start searches.

- **Fast** is the default. It ranks the indexed evidence and can compare close frames locally. For visual descriptions with frame matches, choose **Check scenes in Accurate** to check for lookalikes with the same query and filters.
- **Accurate** checks scene descriptions and questions with the local AI. It can try one revised search if the first evidence is weak. The original question, reviewed names and selected recording stay fixed. The animated display follows the server as it retrieves, checks and revisits evidence. Open **Search activity** for the event times. A supported answer links to its source. If verification is unavailable, review any suggested clips manually. Exact phrases, counts and label filters retain their direct lookups.
- **All matching transcript cues** switches to **Transcript** and checks every matching cue before showing the first page of 20. Select **Fast** to return to **All media**. If you started on **Transcript**, both transcript presets stay there.

Choose **Load more matches** for the next page or **Load all matches** to keep fetching the submitted search in batches of up to 512 matches per list. Each request rechecks permissions and the order of earlier matches. Broad searches can take longer and use more memory. **Stop loading** keeps the pages already loaded. The original answer keeps its citations. If the library or earlier results change, run the search again. In Accurate, **Other candidate clips** lists additional uncited evidence when available. **Review all candidates in Fast** opens the wider ranking for the same search.

If some analyses were unfinished at search time, **Inspect jobs** shows their progress and any failures. Once the jobs finish, choose **Refresh matches** to repeat the search. Editing the query or filters hides the refresh button until you submit again.

**Match** shows relevance out of 100. Open **Why this matched** for the evidence and contributing scores. A score of 80 describes match strength. It does not mean an 80% chance the answer is correct. The evidence label tells you whether the result was verified.

Accurate can check another batch of previously unseen clips from the original ranking if its retry finds no support. The time and clip limits still apply. When previewing clips, **Voice track** identifies a voice label active at that time. A face box shown at the same time cannot establish who spoke.

In **Video frames**, choose **Load more frames** for the next page and **Show individual frames** to separate nearby samples. In **Video clips**, choose **Check more clips** to review another batch even if the previous batch returned no positive match.

For visual descriptions with **Reranker** on, Accurate starts with Fast’s ranking and checks the leading frames. For an action it checks three frames in time order per clip. The **Cited clip** supports the answer. Other visual suggestions appear under **Unverified clips** in their original order, even when one clip is confirmed. **Unsupported** means the check declined that frame. **Suggested** means it still needs review. Use the Fast review button to repeat the search with the same recording and language filters. This option also appears after an inconclusive action check for two reviewed face labels.

Try `River and Sam repairing a bicycle while wearing gloves` for simultaneous actions, or `River and Sam waving while the subtitles say "Three trains"` for a scene timed to exact words. Leave the surrounding scene unquoted. Quoting the whole query requests a transcript match. For a two-person action, the result shows how many clips the local model checked on each pass. Each verified clip has its own source and description. Choose **Review all candidates in Fast** to inspect the broader ranking.

**Reranker** starts on. Turn it off and press Enter to keep the initial ranking. This skips second-pass scoring and the optional frame comparison. Accurate still checks evidence and can retry. Saved searches remember the switch. Older servers without paging may offer **Show more ranked moments** or **Show more shared moments** for up to 100 results.

**Nearby scenes to review** lists unverified suggestions in order of visual similarity. The vertical marker shows the suggested frame. Dots show when face labels were measured. For a two-person search, a single dot marks both labels together at a different time. Two dots show separate observations, one on each side of the frame. Open the preview to check who is visible and what happens. Expand the list to review up to 15 scenes.

**Best scene match** shows the model-supported action interval first when the people were observed nearby and a direct answer is unavailable. The clip starts at the beginning of the displayed playback window. **Jump to match** and **Open recording** use the strongest selected sample. Check the separate face label times before attributing the action to someone. **Possible scene** and **Nearby scenes to review** contain unconfirmed candidates.

Search **All media** for a description. **Combined matches** shows clips with matching object and sound categories or reviewed names. A clip can also have visual similarity, caption matches and on-screen text. Open **Why this ranked** to inspect individual scores, source times and rank contributions. A matching detector label contributes at most once per channel. Each supporting interval must contain the same instant in the same recording. Nearby evidence remains separate. Face and voice labels never establish who is speaking.

Try `clock sine wave` for the generated example. `detected objects with clock` returns detected tracks, `sounds with music` filters sound events, and `objects` continues to list saved mask tracks. The detector uses English category labels. **Sequence** supports both sound and object categories. Paged **All media** searches can rank matching intervals beyond the first 100 per auxiliary channel. Bounded review requests can still limit each auxiliary channel to 100 intervals. Use a direct channel search to inspect an individual timeline.

### Search by reviewed face and voice labels

When you name a face, the field suggests saved voice names from the same recording. When you name a voice, it suggests saved face names. Type part of a name to filter the list. Click a suggestion or use the arrow keys and Enter to copy the spelling. Escape hides the list and keeps your draft. Review the clips before saving.

**Face name** and **Voice name** copy text only. **Merge faces** and **Merge voices** indicate a name already used by another group of the same type. Confirm **Merge** only if those groups belong together.

In **Accurate**, try `face of Alex Rivera`, `voice of Alex Rivera` or `hear applause`. A saved face or voice label constrains the search. A matching sound label uses the sound detector's interval even when a longer subtitle overlaps it. Play the clip to check the audio. Sound search uses indexed events and speaker turns. It does not listen to the original soundtrack again during a query.

Open **At this moment** on a reviewed search result to see the face, voice and sound tracks that overlap the matched frame or interval. Select a time range to play that track in its recording. Up to three examples of each type appear. A match at the edges of the playback preview alone does not qualify. Overlap provides context and cannot confirm who spoke or verify an action. This information requires a current index and access to that type of track.

To reuse a name across recordings, open a whole group in **Faces & voices** or **Search → Voices**. Enter a local alias or open an already named group. Choose **Find matches in other videos**. This option appears when another reviewed recording has an eligible unnamed group and the local comparison model is available. Faces are compared with faces and voices with voices. Each preview shows its own recording, time and number of clips.

Play the examples and check the groups you want to name. Choose one group per video, then select **Save in … videos**. The app saves those groups and the current group together. Changing the draft clears the selections. Cancel leaves all names unchanged. To combine two groups in the same video, review them in that video's cluster editor. The comparison uses temporary samples. It never enrolls an identity or keeps a link that would propagate later renames.

In **All media**, type a full name saved in **Faces & voices**. A name such as `Alex Rivera` searches both kinds of track in the selected recordings. Results show the shared interval when labels coincide, as well as separate appearances and voice turns. Full tracks preserve the surrounding context. The labels remain independent. Matching names and times cannot establish who spoke.

| Search | Evidence required |
| --- | --- |
| `Alex Rivera speaking` | A voice turn with that label, including off-camera speech |
| `Alex Rivera on screen` | A face track with that label |
| `Alex Rivera speaking on screen` | The two labels overlapping in the same recording |
| `Alex Rivera speaking about trains` | A matching caption during the voice turn |
| `Alex Rivera said "Three trains"` | The quoted text in a caption during the voice turn |
| `Alex Rivera wearing green while talking about trains` | A matching frame and caption where both labels overlap |
| `Alex Rivera and Sam together` | An observed face detection for each reviewed label in the same frame |
| `Alex Rivera and Sam Lee` | The same shared-frame check for two complete labels |
| `Alex Rivera and Sam performing a dance` | Both detections on an indexed frame ranked by similarity to “performing a dance” |

Use the full label, including all words. Letter case is ignored for names. A phrase in quotes by itself still searches caption text. Natural-language role cues use English. Search uses the active recording and language filters. Paged All media searches can show matching fragments beyond the first 100 per track type.

For a two-person search, join the two saved labels with **and** or **&**. A first name can expand to one unique reviewed face label in the selected recordings. Use both full labels for ambiguous names. Add **together** to make the intent explicit for short names. Add an action to rank only shared samples with visual evidence. The detector and the visual index can sample different frames, so some real appearances may be missed. If no shared samples are available, use **Review face labels** to check the saved names. **Video frames** can search by scene alone without enforcing either label.

When direct matches exist, **Show weaker suggestions** opens additional results based on similarity or overlapping times. A search with only suggestions shows them immediately. The app can return fewer results than the page limit.

Choose **Verify scene with Ask AI** for a second look at the original action in the selected recording. The local model checks both marked subjects. An action requires three ordered frames. If the first search is inconclusive, the app can try one alternate scene description. Both face labels and the original verification question stay fixed. A source appears with the answer only after verification succeeds.

**Face boxes** and **Speaker labels** start off. Reviewers can switch them on independently on search previews and in the clip player. A face box follows a measured track for at most 250 ms after each observation, within that fragment. Speaker labels follow timed voice turns, including overlapping speech and off-camera voices. A simultaneous face and voice do not establish that the visible person spoke. Missing or unavailable tracks leave the preview clear.

### Look up an unfamiliar object

Open **Identify an object** on a visual result, a detected object, a recognized screen label or in **Tracking & masks**. Choose a suggested category or product code when available. You can also type a description. Check the exact text in **Public search terms** and remove private details.

**Search the web** opens DuckDuckGo in another tab. Only click it if you want to share those words with the public search service. The browser makes a normal web request and may save it in your browsing history. The app sends no media files, account details or library links. The lookup does not add labels or evidence to the recording. Local indexing and search continue to work without the lookup.

## Check a video index

1. On the dashboard, check the frame and cue counts beside the recording. A restricted upload has no search results until it is reviewed and indexed. Only approve material that meets the local non-personal review requirements.
2. Open **Player & transcript** and choose the recording. **Indexed frames** shows the actual sampling times in batches. Select a thumbnail to seek there. **Rebuild video frames** reruns SigLIP 2 alone without replacing the transcript, its corrections or the text vectors. Older videos retain their original sampling until you rebuild. **Rebuild search index** runs the video and text encoders for a video with captions.
3. **Search → All media** shows the size of the current index before you type. Describe a scene. **Visual matches** shows the number of frames actually compared and returns playable clips independently of the transcript. Use **Video frames** to search only by image similarity. **Transcript** restricts search to words.
4. In **All media**, quotes request exact transcript wording while keeping visual suggestions separate from citations. For a quoted search, face, voice and object overlaps are drawn only from the matching subtitle intervals. A subtitle-language filter only limits text. Silent video and intervals without speech stay in the visual search. Standard similarity lookup uses the first 160 characters. A recognized joint voice and face query separates its clauses before embedding. Literal lookup uses the full query.
5. **Jobs** displays the current visual frame count for completed video indexing. A single combined job can include speech transcription, caption embeddings and visual embeddings. The time shown for a visual result is the sampled frame. Play the clip for surrounding context.

For new and rebuilt indexes, the worker checks each decoded picture at low resolution. It embeds the first frame in each observed second and up to four additional frames for motion or scene changes. A hard cut takes priority over a motion sample. Brief or low-contrast actions can still be missed. For an older recording use **Player & transcript → Rebuild video frames** to apply the new sampling. The frame rebuild preserves transcripts and labels. Visual similarity ranks suggestions and does not provide calibrated probabilities.

![Visual search on synthetic media with a silent clip at four seconds](silent-frame-search.png)

## Find two things in the same recording

Choose a recording in **Search** to keep results in one video. **All recordings** clears this filter. The chooser lists all published recordings you can search in the current library, newest first. Older recordings remain available beyond the first 100. Saved text and combined searches retain the selected source. A restricted or removed recording cannot silently expand a saved search to other sources.

- **Scene + speech** takes a visual description of up to 420 characters and the exact words from a caption. Fast and Accurate both keep the words fixed when ranking the scene. You can switch the reranker off for either preset. For example, enter `a green screen` and `train`. Only indexed frames inside those caption intervals compete. A cue ending at 4 seconds excludes the frame at 4 seconds. **Why this ranked** shows channel positions and links to the evidence.
- **Sequence** accepts two events in order. Choose video frames, transcript phrases, on-screen words, object labels, saved face and voice names or local track numbers. Try a red screen followed by a blue screen within five seconds. Both observations must come from one recording. For two visual descriptions each frame must favor its assigned description. A similarity score is a suggestion. Indistinguishable frames provide no directional evidence.
- Use **Play clip** for a bounded preview or select an individual observation to open the original player. Sequence returns up to five nonoverlapping suggestions per recording and 24 overall. Individual track scans report incomplete coverage beyond 1,000 intervals. Gaps in the index can hide real events.

## Find a speaker and a visible subject together

In **Faces & voices**, first review the face and voice groups separately. For example, in a non-personal test recording, name a voice River and a face Atlas. In **Search → All media** or **Ask AI**, try either of these queries.

- “Fetch the segment where River is speaking about hitting a strike and Atlas wearing a black hoodie and glasses hits a strike in a stadium”
- “When Voice ID 1 talks about the train and Face ID 2 wears a blue shirt”

The English query parser recognizes a speech clause followed by a simultaneous visual clause. You can also use the full face or voice ID in either role. The topic must match one current caption using its content words with basic English inflection handling. Quoting the topic requests the phrase as written. A candidate needs an unambiguous indexed voice turn, a face track, the matching caption and a sampled frame at a common instant in the same recording. An overlapping turn cannot establish who spoke the words.

**Why this ranked** shows the visual phrases, per-clause similarities and rank contributions. The player opens the shared interval. **Ask AI** can additionally inspect up to three candidate clips. It outlines the selected face only where the detector measured that face. For an action such as a strike it checks three frames in order within the shared interval, including the ranked frame. Missing measurements leave the action unconfirmed. A second pass checks the proposed description and outcome. Neither pass receives the saved aliases or caption. Review the clip to confirm what happened, especially for a precise outcome, brand or venue. Negative conditions, arbitrary word order and cross-recording identification are unsupported.

## Count or measure indexed moments

In Search, try `Count "Blue Lantern"`, `How many times did the alarm sound?`, `duration of voice "River"`, `last appearance of Atlas` or `all occurrences of screen text "EXIT"`. You can also use `first`, `last`, `count` or `duration of` with `object`, `mask`, `face`, `sound` or `voice` followed by a quoted label. Use **All media** for tracks and clear the subtitle language filter. Choose a recording to narrow the search.

Matching intervals are counted before pagination. Overlapping spans merge within each recording. Touching spans remain distinct. First and last refer to each recording separately. Text results count matching cues, so two mentions within the same cue count once. Track labels come from published detectors or reviewer names. Missing coverage is unknown. Play any interval to check the evidence.

## Play clips and find faces or voices

Select the thumbnail or title of a result, its **Play clip** button or an answer citation to watch it without leaving search. **Loop clip** repeats just the preview. Press **J** or **L** to move five seconds within its bounds and **K** to pause or play. Use **Close clip**, Escape or browser Back to dismiss the preview and keep your results.

**Match** marks the evidence on the timeline. If a frame falls inside a longer interval, **Matched frame** shows its exact timestamp. **Jump to match** and **Open recording** go to that frame. **Playback** includes five extra seconds on each side by default, trimmed at the recording boundaries. For example, a caption from 4.000 to 5.300 seconds plays from 0.000 to 10.300 seconds in a longer recording. The player checks access and duration again when opened.

Overlapping verified windows in **Video clips** play together from the earliest start to the latest end. For frame suggestions, samples within five seconds of the top sample in a recording share a continuous preview. Its timestamp identifies the top sample. The preview range does not establish the exact duration of the action. **Full recording** lets playback continue past the preview and unlocks the entire timeline. **Clip only** restores the preview.

Choose **Settings → Clip previews** or **Clip settings** in the player. Set **Seconds before match** and **Seconds after match** independently from 0 to 60, with up to three decimal places. Changes save automatically in this browser. A single frame has one timestamp. Setting both values to 0 holds that frame still. **Reset to 5 seconds** restores both defaults. Changing playback leaves the index, search scores, citations and ratings unchanged.

### Search by voice

Open **Search → Voices**. Reviewers can browse voice groups in one recording or across the library. Type part of a saved name, an original number such as `Voice ID 7` or a full track or group ID. Press Enter for a single match. If several groups match, choose one by recording title and short ID. Select **Play clip** to check the audio.

Choose **Name voice** or **Rename voice** to change the whole group. Enter a local alias under **Speaker Name** and select **Save**. You can also do this in the **Name** column of **Faces & voices → Voices → All Segments**. The pencil in **Actions** changes just one segment. Reusing another group's name in the same recording offers **Merge**. Check the clips before merging. The same name in two recordings leaves the groups separate.

With a group open, enter a phrase and choose **Filter clips**. This checks the text of overlapping captions. The timing alone cannot prove who said a word. Clear the field to see every clip again. Choose **All voices** to switch groups. Viewers can search for saved names and play approved results without opening the review tools.

Existing groups need no new indexing. If you skipped voice separation, choose **Faces & voices → Voices → Separate voices** on a recording with audio. Unassigned speech remains available in **All Segments**.

### Automatic face and voice groups

When you approve face tracking or voice separation, the worker groups repeated appearances or speaker turns across the recording. The [query-decompose option](models.md#query-decompose-face-grouping) uses SCRFD, ArcFace and two additional face encoders. The default groups measured SFace observations with DBSCAN, then uses EdgeFace Base when installed to check matching appearances across shots. It compares separate speech windows with the [selected speaker encoder](models.md#speaker-models-on-windows). Low-confidence, conflicting and overlapping observations cannot establish a match. The models use local files and discard comparison vectors. A group is an estimate within one recording. Face groups and voice groups stay independent.

The gallery marks automatic groups **Auto**. Choose a portrait or play a voice sample before naming it. Select a group and choose **Add clips** to set it as the destination. Check the other clips or tracks and confirm with **Merge into cluster**. Choose **Move clip** to change a destination or **Separate clip** followed by **Remove from cluster** to keep an indexed clip on its own. **Remove indexed group** deletes the indexed observations and label history after confirmation.

For an existing index, pick the recording and use **Cluster Faces** or **Cluster Voices**. The face gallery opens on **Grouped** when repeated appearances are available. Each card represents at least two face tracks. A track is a stretch of video in which the app followed a face. A person may have many tracks or end up in more than one group.

- **Single tracks** shows appearances that have no other tracks in their group. The gallery opens here if all tracks are separate.
- **All tracks** shows every tracked appearance. **Unresolved** and **Named** filter these by whether a name has been assigned. An unnamed group can have many unresolved tracks.
- Open a portrait to zoom in. Pinning changes the display picture for that group. In **Voice Intelligence**, play one segment at a time or open **Clusters** to review related turns.
- Use **Clip details** for individual controls and **Manage clusters** for bulk edits. Removing an indexed segment deletes that observation. Separating it retains it as a standalone track.

- **Faces** checks individual tracks again, even when they are already in one automatic group. An incorrect automatic group can split, and matching appearances can join across shots. The result shows the comparison method, number of measured tracks and initial group count. The final gallery includes groups connected by further comparisons and tracks left for review. Pinned groups appear first, followed by named groups, with the largest groups first in each section. If any member lacks usable measurements, the app leaves that group and connected proposals unchanged. If two views within one track strongly support different people, the app can leave that track in **Single tracks** for review and compare the rest of the automatic group.
- **Voices** compares whole automatic groups. WeSpeaker uses each eligible turn. ERes2Net uses up to three isolated turns or separate windows from a sustained turn. **All Segments** shows the same voice group for clips grouped together. Hover over the group button to see the original track. Unassigned segments stay playable and are excluded from the **Clusters** count. A group is an estimate and a speaker can still have multiple groups.
- The automatic pass skips groups with manual names, moves or detachments. To add a missing appearance to a named group, choose **Add clips**. Grouping only uses existing detections. **Run again** replaces that channel and its edits.

After **Cluster Faces**, the gallery shows the outcome even if nothing changed. Check how many tracks were protected or had no usable face sample. To review possible matches when there are multiple groups, choose **Suggest face groups** or **Suggest voice groups**. Play each clip. Choose **Select all matches**, clear any incorrect suggestions, then choose **Group selected tracks**. Enter a name and choose **Group & save**. This changes all tracks in those groups. Weaker matches and manual groups always need your review. Use **Manage clusters** to combine groups that do not appear in the suggestions.

For a missing comparison model, use the installation steps below, restart the services and choose **Cluster Faces** or **Cluster Voices**.

1. Open [Faces & voices](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/people) from the sidebar or player. Choose a reviewed, non-personal recording. Each analysis needs separate approval. Use these controls for existing uploads if you skipped an option during ingest.
2. Under **Faces**, choose **Index faces**. Green outlines on thumbnails show the first detection. A cut, gap or ambiguous crossing can create a new track. Face numbers describe appearances and carry no identity.
3. Under **Voices**, choose **Separate voices**. Select a track to play its intervals. Overlapping and short turns can be unassigned. **Filter** matches overlapping caption text, including corrections. This cannot prove which person said a particular word.
4. Use **Name face** or **Name voice** on a clip. Enter a local alias for the reviewed non-personal material. A name applies to every clip in that group. **Find a group** filters the track buttons by alias or original number.
5. Choose **Find similar faces** or **Find similar voices** on a clip to search the whole recording. The studio compares the selected clip against eligible groups in batches of 64. Face comparison needs clear landmarks and ERes2Net needs an isolated turn of at least one second. Review the clips, check matching groups and choose **Group selected tracks**. Enter an alias and choose **Group & save**. Select the saved group to browse its appearances or turns. These manual suggestions leave the existing groups unchanged until you save. For a broader overview, **Suggest face groups** and **Suggest voice groups** compare up to 512 eligible groups across the recording by default. Choose a five-minute window for a narrower pass. Suggestions require review and do not change saved clusters.
6. Use **Edit group** and **Review original tracks** to detach one track. **Ungroup all** restores the original labels. Running the analysis again replaces the reviewed groups. Face and voice groups stay separate.
7. In **Search**, enter the alias on its own in **All media** to find exact name matches, or try `voice named River`, `face named Atlas`, and `object named Backpack`. Quoting the whole query searches spoken or supplied text. Entering an original number still finds its individual clips.
8. In **Search** or **Ask AI** try `Faces`, `Voice 1`, `Speaker 2`, or `Voice 1 with railway`. For an exact text search quote the entire phrase. A label is scoped to a recording. The initial detector can split tracks at five-minute boundaries, so review returning subjects before naming groups.

**All media** also returns playable face, voice and tracked object clips that overlap exact captions and the sampled instant of a visual match. These suggestions are limited to three clips per channel. Open **Faces & voices** to see all intervals.

The test recording shows [two face appearances](face-clips.png) separated by a blank interval. Its [speaker view](voice-clips.png) shows the three turns assigned to Voice 1.

Track analysis runs locally on the CPU. The face detector samples about five frames per second. Speaker separation uses 16 kHz audio. No face crops or speaker vectors are saved. The test fixture uses a drawn avatar and synthesized voices. Personal media, person naming, cross-recording identification and active-speaker linking are outside this local profile.

### Optional model setup on Windows

The following explicit installation verifies SHA-256 hashes. Inspect the [segmentation model](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models), [speaker encoder](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models), [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) and [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) terms for your intended use. Runtime loads only local files.

```powershell
uv venv --python 3.12 .local/people
uv pip install --python .local/people/Scripts/python.exe sherpa-onnx==2.0.4 opencv-python-headless==5.1.0.95 av==19.1.0 numpy==2.5.5 scikit-learn==1.8.0
uv run python -m tools.track_models install
```

### Enable EdgeFace Base on Windows

With the people environment and tracking models installed above, run the following in PowerShell on a CUDA 12 system. Check the [EdgeFace project](https://github.com/otroshi/edgeface) and [ONNX export](https://github.com/yakhyo/edgeface-onnx) terms for your use. The installer checks the model digest before use.

```powershell
$packages = Get-Content profiles/encoders.lock | Where-Object { $_ -match '^(onnxruntime-gpu|nvidia-.*|numpy)==' }
uv pip install --python .local/people/Scripts/python.exe $packages
uv run python -m tools.track_models edgeface
.local/people/Scripts/python.exe -m tools.check_face_groups
```

For a CPU-only installation, substitute `uv pip install --python .local/people/Scripts/python.exe onnxruntime==1.23.2` for the first two lines. Use one ONNX Runtime package per environment. [Restart the API and worker](../RUN.md#restart-after-a-clustering-update). Check **Settings** for **SFace + DBSCAN + EdgeFace Base** under **Automatic face grouping** and use **Cluster Faces** in **Faces** to revisit earlier results.

## Follow faces throughout a recording

[See the controls with one indexed synthetic subject](face-follow.png) or [compare two simultaneous overlays with simulated detections](follow-multiple.png).

1. Open [Tracking & masks](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/tracking), choose a recording and pause when someone is visible. Choose **Select a face** and click an outline or name. **Track this face** from a search result also opens this view.
2. To track another person, pause where they appear, choose **Add a face** and select them. Repeat for anyone else you want to watch. People can appear in different shots. Each switch matches the color of its box.
3. Choose **Play from start** for the whole recording or play from the current position. Each switch shows or hides one person during playback. **Box & name** above the video, beside the mask style menu, switches all overlays together and keeps the individual choices.
4. Click a name to choose whose appearances **Previous** and **Next** jump between. Remove someone with the × beside their row. **Stop following** clears the list. These controls leave your saved groups alone.

Boxes appear only for observed detections. Each box disappears in gaps and returns when the person's group is detected again, including after a cut. Check **Review face groups** for split matches. If there are no detections, check whether face indexing finished in **Faces & voices**.

If **Using the timeline** appears, the running API predates the dedicated lookup. The player uses allowed timeline samples and the current group, with limited navigation in crowded shots. Restart the API in [tab 1](../RUN.md#tab-1--storage-and-api) for the dedicated lookup.

To generate a pixel mask, check **Mask target**. The last face picked in the picture is the target. **Track & mask** generates a mask for one subject in a continuous shot. Changing the navigation focus leaves this target in place.

## Track an object and inspect its mask

[See the editor with a synthetic moving subject](sam-tracking.png).

Open [Tracking & masks](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/tracking) or follow **Tracking & masks** in the player to work at the current playhead. Only use reviewed non-personal video.

1. Choose **Detect scenes** to measure hard cuts locally. Each scene is playable. Select a scene number to position the playhead. Long shots split into clips of up to 30 seconds.
2. For a face, use **Track this face** on its clip. Or pause the video, choose **Select a face**, then click an outline or a face name. The editor seeks to the measured frame and fills in the box and label. If there are no detections, check the Faces index. For any other object, pause on it. Drag a box or use **Center box** and **Adjust box in pixels**. Select **Include** or **Exclude** to refine the prompt with up to 16 points. Click the picture or use **Enter a point in pixels**.
3. Name the object, choose a direction, review the selection and choose **Track & mask**. **Until cut or loss** follows the subject through the shot. SAM carries the last accepted silhouette into overlapping windows of up to 120 native frames or five seconds. When a subject moves quickly or the mask changes abruptly, the tracker checks nearby pixels at several sizes for a distinctive match. It can retry once per missed frame using that location or the previous measured mask. Only fresh SAM predictions are shown. A cut, timestamp gap, lost target or video boundary ends the run. Use a fixed length to preview one window. CPU inference can take several seconds per frame.
4. Use **Box & name** above the video beside **Mask style** to show or hide the moving frame and its label. You can switch it during playback without changing **Highlight**, **Blur** or **Cover**. Choose **Outline** for the box and name alone or **Off** to hide the entire preview. A manually drawn selection stays visible while you edit it. Frames without a mask have no mask overlay. Watch for errors at occlusions, fast motion and cuts.
5. Use **Play track** for playback that stops on the last masked frame. **Refine here** opens the measured frame and its box as a new prompt. **Extend forward** and **Extend backward** start at the tracked boundary. Inspect the selection and approve the next clip. If tracking stops, **Redraw at first miss** opens the first unmasked frame in the tracking direction. The name, direction and length carry over. Draw a new box only if the target is visible and approve it separately. Each approved clip keeps its own overlay.
6. Use **Rename** to change a saved mask name without rerunning SAM. This changes the mask label independently of the face or voice groups. **Edit as new** restores the prompt with the current name for another run. The previous result stays available until removed. Delete individual previews using the trash button. **Search** accepts `objects`, `masks`, `object named backpack` and `scenes`. Open a tracked object's title to see its overlay.

These are local previews. The original video and audio stay intact. Preview blur and cover are unsuitable for sharing or redaction. There is no protective export.

In **Player & transcript**, enable **Show tracks**. Choose **Highlight** for a saved mask. **Box & name** controls the face and mask annotations while the selected mask keeps playing.

### Install the optional mask processor on Windows

The worker reads five pinned files from [SAM 2.1 Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5) and verifies their digests before loading. The installer runs only on explicit request. Reuse an existing environment if present.

```powershell
uv venv --python 3.12 .local/masks
uv pip install --python .local/masks/Scripts/python.exe torch==2.16.0 torchvision==0.29.2 transformers==5.27.1 pillow==13.0.0 numpy==2.5.5 av==19.1.0 safetensors==0.8.0
uv pip install --python .local/masks/Scripts/python.exe --no-deps --editable .
uv run python -m indexer.providers.mask install
```

GPU masks share the Windows CUDA 12.8 environment with Ask AI. Complete the [shared setup](models.md#ask-ai-and-corrective-retrieval) through the import check using `profiles/gpu.lock`. The Ask AI weight download is optional. After the mask model setup, verify motion separately. Runtime selection prefers a verified GPU installation and uses CPU when the GPU has less than 2,500 MiB free.

```powershell
$python = ".local/masks-gpu/Scripts/python.exe"
& $python -m tools.check_motion
if ($LASTEXITCODE -eq 0) { Set-Content -LiteralPath .local/masks-gpu/verified -Value "motion fixture passed" }
```

### Check tracking with generated video

Use the same Python environment that loads SAM. Each command creates a temporary H.264 clip with a known target. The fast checks require all ten frames in order with at least 0.80 mask overlap on each frame. The replacement check must stop after the two original frames, even though a similar shape continues moving. These are regression checks on generated video. They do not establish accuracy on recordings.

```powershell
& $python -m tools.check_motion --reverse
& $python -m tools.check_motion --fast
& $python -m tools.check_motion --fast --reverse
& $python -m tools.check_motion --zoom
& $python -m tools.check_motion --zoom --reverse
& $python -m tools.check_motion --replacement
& $python -m tools.check_motion --occlusion
& $python -m tools.check_motion --disappear
```

## What works and what remains

Every UI phase from P24 to P33 is partially implemented. A working control does not certify its entire phase. The links below use the fixed seed ID of the local Studio library.

| Phase | Available in this checkout | Still missing or incomplete |
| --- | --- | --- |
| P24 | [Dashboard](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203) with list and grid, filtering, visible-only playback previews, [Ingest media](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/import) with multiple files, folders, resumable parts, optional SRT, non-personal review and deletion | General media approval, full intake checklist, coverage, stream selection, long recordings and other processing profiles |
| P25 | [Jobs](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/jobs) with activity filters, detail and state-specific actions | Live source controls, lag, retention and recovery timelines |
| P26 | [Search](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/search) with visual, transcript and combined lookup and language controls | Complex clauses, visual references and language validation |
| P27 | Click a matching frame, inspect the reason, rate a clip, ask a bounded question and save a private search | Large result sets, full context recovery and general grounded answers |
| P28 | Open a recording or citation for source playback, stepping, sampled frames, face selection, mask highlights, voice turns, index repair and time entry | Proxy and variable-rate playback matrix, audio and stills |
| P29 | In review, click a timeline cue or filter the transcript | Word follow, waveform, long-window navigation and diaries |
| P30 | Select a box, refine points, track and preview masks on short clips, find scene cuts | Speaker attribution, performance on difficult footage and verified redaction |
| P31 | Edit a supplied subtitle, save and undo | Track edits, conflicts, publication lineage and crash recovery |
| P32 | [Graph](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/graph) offers a network, synchronized table, scoped citations and player return | Entity resolution, alias review, verified personal links and private diaries |
| P33 | [Privacy](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/privacy) shows restrictions, transcript export history and withdrawal for a bound participant | Complete purge, redaction, media exports, administration and restore validation |

## Graph controls

Choose a recording or explore the current library. The graph reads up to 100 caption observations, 16 intervals per track type and a first indexed frame for up to 16 recordings. Select **Tracking & masks** to approve screen text or detect scenes and **Faces & voices** for the corresponding optional tracks. Dotted lines connect time intervals that overlap in the same recording. Select a moment to inspect its linked tracks. The display limits overlaps to a nearby example of each other type. A link describes timing only. A recording contains a timed moment. A moment quotes a subtitle. Identical original text in the same language shares a subtitle node. Names alone never establish a person's identity, presence or speech. Repeated uploads appear as distinct recording IDs, even when their titles match.

- Click a node or focus it and press Enter. Select a line to inspect its cue. The right panel groups linked evidence by source.
- Set **1 hop** for direct neighbors or **2 hops** for the next layer. **All** returns to the full filtered graph. The search box matches text, file names, short recording IDs and timestamps.
- Drag nodes or pan the background. Scroll or use the zoom buttons, center the selected node or reset the layout. Table view provides keyboard access to the same relationships.
- Open a timestamp to seek. **Back to graph** restores the filter and selection within the same workspace. A new session or library starts with an empty selection.

## Branch references

The search implementation draws on visual and dialogue retrieval in `origin/main:core/retrieval/search.py`, weighted ranking in `origin/query-decompose:core/retrieval/hybrid.py` and timestamped channel scores in `origin/revamp:apps/api/retrieval/fusion.py`. The local app combines ranks, keeps each model’s original score and uses cue boundaries to group suggestions. A grouped scene can include matches at different times. Inspect their individual timestamps before interpreting an overlap.

The visual reference was the embedded demo in `main` at `e92a78c`, including `assets/demo.gif` and `Demo Video.mp4`. The layout draws on the sidebar, dashboard and theme switch from `origin/arch-revamp` at `60199d1`, light and dark colors from `origin/revamp` at `0ad826b` and navigation and source context from `new-revamp` at `604e39a`. The demo's indigo selection and gradient wordmark supersede the guide's mint branding. The theme, recording layout and caption defaults persist in browser storage. The application keeps transfer handles in session storage and saves searches on the server only on request.

## Reviewing uncertain results

Search for all terms or enclose a literal subtitle in double quotes. For the demonstration type `When do the subtitles mention "Blue Lantern"?`. A supported answer cites a supplied cue. Open **Why this matched**, check its language and source, then open the timestamp. Compare the neighboring frames and the supplied text. An absent match cannot establish what happened outside the indexed channel.

Use Tab and Shift+Tab to navigate, Enter to search and Shift+Enter to insert a line break. In review, use the frame buttons or comma and period outside text fields and the native player. The generated video changes from black to blue at four seconds. The caption proves what the sidecar says. There is no recorded speech. A reviewer can correct a subtitle and undo that correction. A visual similarity score ranks samples and cannot verify a person's identity.

Diarization edits, protective redaction, individual exclusions and exports are unavailable. Do not ingest personal media or rely on this profile to sanitize a file. On the seeded viewer account, **Privacy** can request withdrawal when a participant binding is current. This restricts the library and schedules cleanup. It does not certify that deletion has completed. Ask the responsible operator to verify cleanup before any reuse.

## Local data boundary

The local web client, API, worker and services use loopback addresses. The search and review paths use the local database, media files and optional local model processes. The browser loads fonts from the application. Dependency installs, image builds and the explicit model fetch contact the relevant public registries. They do not require sending the test recording or search text. Keep the development API, browser server, environment files, decryption key, data directories and backups private. No cloud inference, external export or production identity provider is configured in this demo.

### Batch intake and player tracks

From **Ingest media**, select multiple recordings or choose a folder. The queue pairs a sidecar only with an unambiguous match in its directory. Review the batch settings before indexing. Keep this page open for pending transfers. Each accepted recording has its own job.

Open **Show tracks** in the player to see available face positions, speaker turns and surrounding events. Click a face box to open Tracking & masks at that exact sample. Choose **Highlight** beside a saved mask to jump to the first covered frame and see the segmented region during playback. Click again to hide it. Gaps stay transparent. Overlapping speaker turns are shown independently. Temporal overlap alone cannot identify a speaker.

### Transcript downloads

Use **Export transcript** on a reviewed local recording to preview the cue count and time range in SRT, VTT, text, CSV or JSON. Only approve a non-personal copy after checking the text. The server checks the source, current permissions and correction versions again when delivering the file. A preview expires in five minutes and can be used once. The limit is 10,000 cues and 8 MiB of cue text. Downloaded copies remain on the computer after library deletion. **Privacy → View export history** lists the last 30 previews and approved downloads for the current reviewer.

### Index coverage and feedback

Open **Settings → Index coverage** to inspect the reviewed library or select one recording. Indexed frame totals count current image embeddings. The local models panel reports which providers can be loaded. A provider can be installed before a recording has any matching index data.

Select **Play clip** on a result to review its evidence and rate the match. Ratings retain an outcome and a channel for the current account. They do not retain the query, source identifier, clip time or transcript and do not retrain the models.

### Organize face and voice clusters

Open **Faces & voices**, choose the recording and select **Faces** or **Voices**. Use **Manage clusters** to select complete clusters, expand a card to select individual tracks, or check individual clips on any page. Uncheck clips to leave them where they are. Review the cropped face thumbnail or play an isolated voice sample when available. **Move clip** on a result starts with just that appearance or speech turn. Changing a filter preserves your selections.

- **New cluster** groups the selection under an optional name. Leave it blank for a numbered cluster.
- **Move or merge** lets you choose an existing destination. Choose the cluster whose group ID and reviewed name you want to keep. It can be one of the selected clusters or another existing cluster.
- **Separate → Remove from cluster** keeps the clips searchable. A single turn split from a longer track gets a new track number. Its original timing, transcript links and media stay intact.
- **Edit group** changes the name. **Remove indexed group** is a separate deletion action with confirmation.

Use **Select all** to check all editable tracks matching the filters across pages. Use **Unnamed only** to work through new IDs. Type directly on the cards, press Enter to advance and use **Save names** to apply the edits. Each name is saved independently. If a save fails, unsaved names stay in the editor.

Manual corrections work without a similarity match. They affect this recording and channel only. Uncertain tracks are read-only. Refresh after a conflicting edit. A new run of the underlying detector replaces its tracks and labels.

### Removing an indexed group

In **Faces & voices**, open a group with **Edit group**, **Name face** or **Name voice**. Select **Remove indexed group** and check the number of appearances or turns before confirming. To keep the other members, use **Review original tracks** and detach one track first. Removal clears indexed detections or turns for that group and its label history. The source recording, transcript and separately approved masks remain. A later analysis of that source may detect those appearances again.

## Ask AI

Choose **Ask AI** from the library sidebar. You can also use **Review this search with Ask AI** from a compatible search to carry its question and recording filter into the composer. Choose **All media**, **Visual matches** or **Transcript** and optionally limit the question to one recording. A missing model or incomplete index is reported beside the results.

| Try | What is checked |
| --- | --- |
| `What time does the train leave?` | Retrieve related sources, extract a caption or interpret a frame, then check the proposed answer with the cited source. |
| `Find a blue screen` | Compare indexed frames with the scene and inspect the actual sampled image. |
| `show "a blue screen" during "train leaves"` | Require an exact caption and a matching frame inside its interval. Use All media. |
| `"Blue Lantern"` | Return the exact current caption and a playable clip. |
| `What was said after "Blue Lantern"?` | Read the following non-overlapping caption in the same recording. |
| `"station" then "train"` | Find two non-overlapping captions in order with up to fifteen seconds between them. |
| `face named Atlas`, `voice named Atlas`, `object named Atlas` | Find a permitted named track. A face appearing during a voice turn does not establish who spoke. |

The answer links to its cited clip. **Play clip** previews a bounded interval. **Previous line** and **Next line** fetch the current neighboring caption. If the referenced cue has changed, ask again. The steps show the retrieval route, the candidates considered, any retry and the support decision. Other candidates can disagree with the cited source. An empty or rejected search cannot prove that something never happened.

**Stop** cancels the pending request. **Recent questions** keeps up to six questions with their scopes in workspace memory. Selecting one restores the form and requires a fresh search. **Clear history** removes that list. See [local models](models.md#ask-ai-and-corrective-retrieval) for the optional answer model and current limitations.

## Why a clip appeared

Open **Why this clip**, **Why this matched** or **Why this ranked** on a result. **Why this answer** expands the cited source in Ask AI. The card shows which evidence supports the match and how the score was calculated. Where a time link is available, select it to inspect the caption or sampled frame. A revised search can bring a clip into the list even when the original search missed it.

**Rerank score** compares the strongest candidates for this request. Expand the details to see the original position, the initial score and which second pass ran. **Local MiniLM** checks relevant text against the query. **Indexed signals only** uses the existing matches. Joint searches check how well the weakest requested visual detail ranked. Individual score scales differ. See [second-pass ranking](evaluation.md#local-second-pass-ranking).

Search sorts results by the evidence behind each match. Within a result type, ties use the rerank score when available or the original comparable score. Equal scores keep their original order. Clips without a rating come last.

| Badge | What the app checked |
| --- | --- |
| **Source checked** | The source supports the stated check. For example, an exact quote appears in a current caption. The caption can still contain errors. |
| **Condition matched** | An indexed filter, such as two reviewed faces appearing together, passed. |
| **Suggested** or **Scene suggested** | The model found a similar sample. For a two-person action search, both face labels matched, but playback is needed to confirm the action. |
| **Unsupported** | A source check declined the match or the similarity was nonpositive. |

The scores inside the explanation rank results for one query. They cannot establish identity or estimate the probability that the entire request is correct. See [score calculations](evaluation.md#auditing-result-scores).

## Find clips by face or voice ID

Open **Faces & voices**, choose the recording and expand **Face ID** or **Voice ID** on a clip. **Find clips** opens Search scoped to that recording and track. **Copy ID** copies the full track ID. Paste it into **All media** in Search or Ask AI. A short prefix in a card helps distinguish tracks. Expand the card to copy the complete value.

| Example | Result |
| --- | --- |
| `Face ID 2` or `Face #2` | Appearances of the original numbered track, including after a rename. |
| `Voice ID 1` or `Speaker #1` | Indexed turns for that voice number. |
| `Voice ID 1 saying "railway"` | Voice turns overlapping a caption containing the phrase. Overlap cannot verify who said it. |
| `Face ID 2 with train` | Face appearances overlapping a caption containing the word. |
| Full track UUID | Clips from that exact face or voice track. You can also prefix it with `Face ID` or `Voice ID` to require the type. |
| `Face group ID` or `Voice group ID` followed by the group UUID | All current tracks in the saved group. Use **Find group clips** or **Copy group search** on a grouped clip. |

Short numbers repeat across recordings. Select a recording to narrow the results. A full ID targets one indexed track and stays the same through renaming and grouping. Removal or replacement of the index can retire an ID. Sequence search accepts the matching track ID, number or name in either face or voice step. To search for the literal text of an ID, quote it. Searches respect current library access and analysis permissions.

For longer lists use **Next clips** and **Previous clips** in Search. Each page requests up to 20 clips with the same ID, recording and language constraints. The server checks current access on every request. Ask AI shows a shorter list. Expand the ID on one of its results and choose **Find clips** to open that track in Search.

### Browse a recording by chapter

In Review, expand **Chapters and events** to see the chapter containing the playhead. Browse other chapters with the selector. **Current chapter** returns to the playhead. Select an interval or a representative frame to pause and seek to its exact presentation time. The highlighted interval follows playback. The panel requests the selected chapter on demand and remembers the selection in the current tab’s navigation history.

Chapter boundaries use visual changes, caption pauses and time limits. The first overlapping caption supplies the excerpt. Recordings indexed before this feature get chapters on a new import or a video frame rebuild. A recording without visual embeddings can still show timed intervals without representative frames.

### Choose a group preview

In **Faces & voices**, find the clip you want and select **Use as group photo** or **Use as voice preview**. The gallery and cluster editor use the strongest measured face in that clip or the selected isolated turn. Choose **Reset group preview** on the selected clip to resume automatic selection. Overlapping speech and uncertain tracks are excluded.

The choice refers to the existing clip within this recording. It does not copy a crop, create a voiceprint, change similarity scores, rename a group or confirm an identity. A move to a different group can invalidate the choice. Removing the underlying track erases its preview references.

### Correct event boundaries

Open **Edit event boundaries** in a chapter. Position the player inside an interval to split it, or select an interval to merge it with the preceding one in that chapter. Check the proposed times and save. **Restore automatic boundaries** removes the manual override for that chapter. Keyframes retain their measured timestamps. The transcript, speech turns, original media and search evidence are unchanged.

Edits refer to the current recording revision and chapter. If another update wins the race, reload the chapter before applying a change. Rebuilding into a different chapter layout can leave prior adjustments outside the new outline.

## Search while ranking runs

The animated waveform shows that a request is running. The clock shows elapsed time in the browser. Press **Stop** to cancel and keep the draft. The animation follows the system setting for reduced motion.

Open **Search activity** to see the steps the API started, in order. Each time is relative to the start of the server search. A step can return no matches or fall back to another method. Use the evidence and coverage shown with the results to judge the outcome. The scope totals describe the available index for the selected recordings. The final frame count reports the comparisons for that request.

All media, Transcript and Scene + speech support per-step updates. Video frames and Sequence show their current operation and elapsed time. Older servers can return a single response without stage details. The interface never estimates a completion percentage or delays results for an animation.

Search can show up to three early subtitle matches for ordinary text queries. These are previews while the system checks the other sources. The final ranked list replaces them. Compound visual requirements and aggregate answers bypass the preview. Changing the query or leaving search cancels the pending request.

The authenticated library POST to `/search` uses the same body and request protections in both modes. With `Accept: text/event-stream`, each `progress` event carries a fixed `stage` name and `elapsed_ms`. An optional `captions` event contains an `items` list. A final `result` event contains the complete response. A stream error includes a numeric `status` when available. A client must discard any preview on failure or interruption. The default response remains JSON.
