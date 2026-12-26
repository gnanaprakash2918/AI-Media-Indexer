# Motion in the studio

[System architecture](architecture.md) · [Studio guide](ui.md) · [Animated logo](motion/mark.svg) · [Download the demo](https://github.com/gnanaprakash2918/AI-Media-Indexer/raw/refs/heads/main/docs/motion/studio.mp4)

The dashboard uses motion to draw attention to newly loaded totals. Search uses it to show which type you selected. A separate status area reports what the server is doing during a search.

[![Three paths from a library response, a selected search type and a search request through React to browser feedback. Reduced motion preserves all three states.](motion/architecture.svg)](motion/architecture.svg)

## Follow the data

1. **Library totals.** [Home](../apps/web/src/features/library/Home.tsx) filters authorized recordings and adds up their durations and frame counts before pagination. [LibrarySummary](../apps/web/src/features/library/LibrarySummary.tsx) shows the actual values as soon as they arrive. When `aria-busy` changes to `false`, the recording stack unfolds, the clock sweeps and the scanner passes over the frames. Changing a filter updates the values without replaying the sequence.
2. **Search type.** [SearchPage](../apps/web/src/features/search/SearchPage.tsx) keys [SearchSignal](../apps/web/src/features/search/SearchSignal.tsx) by the active type. Changing type mounts a new symbol. Editing a draft leaves the symbol in place. The waveform uses fixed amplitudes and reads no audio. The selected button exposes `aria-pressed` and keeps keyboard focus.
3. **Search progress.** The [HTTP client](../apps/web/src/api/client.ts) forwards progress events to the current request. SearchPage checks for cancellation before forwarding each step to [SearchActivity](../apps/web/src/features/search/SearchActivity.tsx). Its status text identifies the current stage. The moving indicator conveys activity without estimating a completion percentage.

## Timing and accessibility

| Interaction | What moves | Where to change it |
| --- | --- | --- |
| Library loads | Three illustrations start at 0, 140 and 320 ms. The last finishes at 1,180 ms. | [Library motion](../apps/web/src/features/library/library-motion.css) |
| Switch list or grid | The collection enters as one surface over 160 ms. The view indicator slides for 180 ms. | [Library layout](../apps/web/src/features/library/library.css) |
| Choose a search type | Wave bars rise in sequence over 703 ms in total. The desktop underline expands for 180 ms. | [Signal](../apps/web/src/features/search/signal.css) and [search controls](../apps/web/src/features/search/search.css) |
| Enable reduced motion | CSS animations and transitions stop. Numbers, icons, focus rings, selected controls and progress text remain available. | [Shared tokens](../apps/web/src/styles/tokens.css) |

Decorative SVGs are hidden from assistive technology. The UI never waits for an animation to finish before accepting input. The [review player](architecture.md#playback-and-corrections) uses the presented frame time for evidence overlays.

## Preview and verification

The 15-second silent video opens with the logo, switches the library to grid view, enters a transcript query and enlarges three search symbols. Its three recordings, thumbnails and query are synthetic. The camera moves and time ruler belong to the video. The [README](../README.md) uses a short, single-play preview and a still fallback.

After [local setup](../README.md#setup), leave ports 18000 and 15173 free and run the browser checks from the repository root.

```sh
npm --prefix apps/web run e2e -- p24 p26
uv run python -m tools.verify P39
```

The [dashboard tests](../apps/web/e2e/p24.spec.ts) and [search tests](../apps/web/e2e/p26.spec.ts) cover keyboard interaction, narrow viewports and reduced motion. The [source packager](../tools/release.py) verifies the reviewed GIF and PNG by digest. Git excludes the full video from source archives. Keep application media, private recordings and local credentials outside the repository.
