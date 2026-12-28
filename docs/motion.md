# Motion in the studio

[System architecture](architecture.md) · [Studio guide](ui.md) · [Animated logo](motion/mark.svg) · [Download the demo](https://github.com/gnanaprakash2918/AI-Media-Indexer/raw/refs/heads/main/docs/motion/studio.mp4)

The illustration on the dashboard and sign-in screen is a short animated sunrise. The viewfinder settles around the sun as the birds cross the lake. The artwork uses local SVG paths and never reads a recording. Use **Replay landscape animation** on the dashboard to run it again. The recording list, filters, counts and keyboard focus stay in place.

The file picker shows the kinds of media you can import. The three icons spread apart on hover or keyboard focus. Once you choose a file, a checkmark and the filename replace them. The upload controls report transfer progress separately.

[![Three paths from a library response, a selected search type and a search request through React to browser feedback. Reduced motion preserves all three states.](motion/architecture.svg)](motion/architecture.svg)

## Follow the data

Recording cards use concentric corners. The outer radius includes the thumbnail radius, padding and border. Before a frame arrives, the fallback art uses a masked dot or groove pattern with multiply blending over an OKLCH gradient. That decorative layer disappears when the canvas has a frame. The poster, captions and evidence boxes keep their original colors.

1. **Library totals.** [Home](../apps/web/src/features/library/Home.tsx) filters authorized recordings and adds up their durations and frame counts before pagination. [LibrarySummary](../apps/web/src/features/library/LibrarySummary.tsx) shows the actual values as soon as they arrive. When `aria-busy` changes to `false`, the recording stack unfolds, the clock sweeps and the scanner passes over the frames. Changing a filter updates the values without replaying the sequence.
2. **Search type.** [SearchPage](../apps/web/src/features/search/SearchPage.tsx) keys [SearchSignal](../apps/web/src/features/search/SearchSignal.tsx) by the active type. Changing type mounts a new symbol. Editing a draft leaves the symbol in place. The waveform uses fixed amplitudes and reads no audio. The selected button exposes `aria-pressed` and keeps keyboard focus.
3. **Search progress.** The [HTTP client](../apps/web/src/api/client.ts) forwards progress events to the current request. SearchPage checks for cancellation before forwarding each step to [SearchActivity](../apps/web/src/features/search/SearchActivity.tsx). Its status text identifies the current stage. The moving indicator conveys activity without estimating a completion percentage.

## Timing and accessibility

| Interaction | What moves | Where to change it |
| --- | --- | --- |
| Open the dashboard or sign in | The scene settles in four seconds. Reduced motion shows the still composition and hides the replay button. | [Landscape](../apps/web/src/app/StudioScene.tsx) and [layer timing](../apps/web/src/app/scene.css) |
| Navigate or change theme | The sidebar resizes over 220 ms. Its edges fade only where more links are available. Focusing a link clears the mask. The sun and moon crossfade through a short blur. | [Workspace](../apps/web/src/app/workspace.css) |
| Change appearance | A 440 ms circular wipe starts at the theme button in browsers with view transitions. Navigation or a library change cancels the snapshot. | [Appearance](../apps/web/src/app/Frame.tsx) |
| Hover or focus the brand | The letters briefly decode from index marks. The link keeps its accessible name. | [Wordmark](../apps/web/src/app/workspace.css) |
| Confirm a change | Up to three confirmations stack, with a drawn checkmark. Each lasts five seconds and pauses on hover or focus. Changing the same preference replaces its confirmation. | [Notifications](../apps/web/src/app/Toasts.tsx) |
| Open navigation on a small screen | The drawer expands from the menu button in 220 ms. Escape returns focus to the button. | [Header](../apps/web/src/app/Frame.tsx) and [drawer](../apps/web/src/app/workspace.css) |
| Press a switch | The thumb flattens on press and slides into the selected position on release. Captions, overlays and the reranker keep their keyboard controls. | [Shared controls](../apps/web/src/styles/base.css) |
| Choose a recording | Audio, video and subtitle icons spread over 260 ms. The checkmark settles in 300 ms. | [File picker](../apps/web/src/features/library/library-motion.css) |
| Inspect a face group | Up to three portraits spread apart on hover, keyboard focus or expansion. Missing samples show the standard face icon. | [Face groups](../apps/web/src/features/search/MappingBrowser.tsx) |
| Library loads | The heading, first total, section label and list thumbnails share a left edge on desktop. The overlapping reel sheets fade as one group while they spread. The three illustrations start at 0, 140 and 320 ms. | [Library motion](../apps/web/src/features/library/library-motion.css) |
| Filter the library | Changed digits roll from their previous values over 350 ms. The current totals are available as text immediately. | [Totals](../apps/web/src/features/library/LibrarySummary.tsx) |
| Drag in files | Available drop targets lift and highlight. The check draws when a file is selected. | [File picker](../apps/web/src/features/ingest/ImportWizard.tsx) |
| Scroll the recording carousel | In browsers with scroll-driven animations, cards recede near the edges. Selection and keyboard focus keep a card at full size. | [Shelf styles](../apps/web/src/features/library/recordings.css) |
| Switch list or grid | Visible posters move from their previous positions and resize in place over 290 ms. Each starts 23 ms after the last, up to 92 ms. Another layout choice redirects them from their current positions. The original canvas stays mounted. | [Library layout](../apps/web/src/features/library/Home.tsx) |
| Load or filter recordings | Placeholders follow the chosen layout after 180 ms. On wide screens the filename filter expands on focus and stays open while it has a value. | [Recordings](../apps/web/src/features/library/Home.tsx) and [library motion](../apps/web/src/features/library/library-motion.css) |
| Drag the recording shelf | The held card tilts and the shelf gives slightly at either end. Releasing a drag keeps the current selection. Use the recording picker, arrow buttons or keyboard to navigate without dragging. | [Recording shelf](../apps/web/src/features/library/RecordingShelf.tsx) |
| Flick the shelf | Release speed determines how far the shelf coasts before snapping to a card. Pause before releasing for precise placement. Touch, keyboard input, a mouse wheel or resizing stops the glide. The first tap during a glide brakes without opening a recording. Reduced motion snaps immediately without momentum. | [Shelf gestures](../apps/web/src/features/library/RecordingShelf.tsx) |
| Page through recordings | The 44 px arrows hint at the direction of travel and snap to a card near 80% of the shelf width. At either limit the shelf springs back over 360 ms. Starting another gesture cancels the rebound. | [Shelf navigation](../apps/web/src/features/library/RecordingShelf.tsx) |
| Review a deletion | The dialog names the recording, explains what will be lost and states that deletion cannot be undone. Focus starts on the heading. Tab reaches Cancel first. Escape returns to the recording's delete button. | [Delete dialog](../apps/web/src/features/library/DeleteRecording.tsx) |
| Delete a recording | After reviewing the warning, hold for 900 ms and release on the button to delete. Move away or release early to cancel. **Delete without holding** offers a separate confirmation. | [Delete dialog](../apps/web/src/features/library/DeleteRecording.tsx) |
| Choose a source and upload | The highlight glides between Files and Video link. During a file transfer the upload button fills from confirmed bytes. Checking the file and approving it are separate steps. | [Import wizard](../apps/web/src/features/ingest/ImportWizard.tsx) |
| Choose a search type | The selected icon settles over 360 ms and matches the symbol in the waveform. The wave bars rise in sequence over 703 ms. | [Signal](../apps/web/src/features/search/signal.css) and [search controls](../apps/web/src/features/search/search.css) |
| Explore example queries | All media starts with two examples per category. More examples expands each group in place. A mask reveals five additional choices over 260 ms as the plus and minus crossfade through a blur. Escape closes the groups and restores focus to the toggle. Selecting a query focuses the editor. | [Example searches](../apps/web/src/features/search/SearchExamples.tsx) |
| Submit a query | The button shows Searching on the first frame while the request is pending. The arrow fades into a spinner. The activity panel provides a 44 px Stop button. On success the checkmark pulses once over 460 ms. | [Search controls](../apps/web/src/features/search/search.css) and [activity](../apps/web/src/features/search/activity.css) |
| Follow a search | The last four reported steps form a trail on wider screens. Expand Search activity for step names and elapsed times on any screen. When the request succeeds, the waveform in the heading becomes a check in place over 260 ms. Results appear immediately. | [Search activity](../apps/web/src/features/search/SearchActivity.tsx) |
| Compare early and final results | The summary reports loaded transcript cues. **Ranking updated** appears when the ordered cues or scenes differ from the preliminary ranking. A restart clears the comparison. The label remains visible with reduced motion. | [Ranking comparison](../apps/web/src/features/search/SearchPage.tsx) |
| Read a transcript match | Literal phrases in the submitted query stand out in early results, final cues and cited answers. The opening quote hangs in the leading margin, including for right-to-left text. The displayed words and timestamps come from the original result. | [Transcript results](../apps/web/src/features/search/SearchPage.tsx) |
| Switch search types | The underline glides from the previous button to the selected one, including across rows on a phone. | [Search page](../apps/web/src/features/search/SearchPage.tsx) |
| Save a search | The heart fills when the service confirms a save. It reflects the query, recording, search type, language, mode and reranker setting. Press it again to remove that saved search. | [Search controls](../apps/web/src/features/search/search.css) |
| Swipe a saved search | Swipe left to expand Edit and Delete, or use their buttons directly. Swipe right or press Escape to close. Edit loads the definition without running it. Deletion collapses the empty space only after confirmation from the service. | [Saved search actions](../apps/web/src/features/search/SavedSearchRow.tsx) |
| Focus the query field | A single OKLCH highlight moves along the top border in 820 ms. The focus ring remains until focus moves away. The search symbol resolves from a slight blur when switching types. | [Search controls](../apps/web/src/features/search/search.css) |
| Enable reduced motion | CSS animations and transitions stop. Numbers, icons, focus rings, selected controls and progress text remain available. | [Shared tokens](../apps/web/src/styles/tokens.css) |

Both themes use the [OKLCH palette](../apps/web/src/styles/tokens.css). Each family shares a hue across its shades. Colored actions cast a tinted shadow and the active navigation item uses a gradual, eased gradient. Keyboard focus retains a solid outline. Code and timecodes request tabular figures with slashed zeros in supporting fonts.

Full pages use the small viewport height so mobile browser chrome can appear without shifting the layout. The drawer follows the dynamic viewport to keep the last link reachable. The two icon sets share a 1.8 unit stroke on a 24 unit grid.

Decorative SVGs are hidden from assistive technology. The UI never waits for an animation to finish before accepting input. The [review player](architecture.md#playback-and-corrections) caps video and transcript height at 54% and 70% of the dynamic viewport. It uses the presented frame time for evidence overlays.

## Link previews

The [studio card](../apps/web/public/studio-card.png) uses the wordmark and a still of the SVG sunrise. Every route shares the same static title, description and 1200 × 630 image, including before sign-in. Set `VITE_PUBLIC_ORIGIN` to the public web origin when building for a host that serves link previews. The build uses only its scheme, host and port. Local builds use the root-relative image path. The release packager checks the reviewed image digest.

## Preview and verification

The earlier 15-second silent video predates the landscape. It opens with the logo, switches the library to grid view, enters a transcript query and enlarges three search symbols. Its three recordings, thumbnails and query are synthetic. The camera moves and time ruler belong to the video. The [README](../README.md) uses a short, single-play preview and a still fallback.

After [local setup](../README.md#setup), leave ports 18000 and 15173 free and run the browser checks from the repository root.

```sh
npm --prefix apps/web run e2e -- p05 p24 p26
uv run python -m tools.verify P39
```

The [dashboard tests](../apps/web/e2e/p24.spec.ts) and [search tests](../apps/web/e2e/p26.spec.ts) cover keyboard interaction, narrow viewports and reduced motion. The [source packager](../tools/release.py) verifies the reviewed GIF and PNG by digest. Git excludes the full video from source archives. Keep application media, private recordings and local credentials outside the repository.
