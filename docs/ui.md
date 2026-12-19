# Finding your way around the local studio

Open [the studio](http://localhost:5173/), select **Reviewer** and click **Enter studio**. The seeded reviewer can choose Studio or Workshop. To access the other screens, open a library. At up to 900 CSS pixels, the menu button opens the sidebar. Viewer, operator and administrator accounts have different permissions.

## What works and what remains

Every UI phase from P24 to P33 is partially implemented. A working control does not certify its entire phase. The links below use the fixed seed ID of the local Studio library.

| Phase | Available in this checkout | Still missing or incomplete |
| --- | --- | --- |
| P24 | [Dashboard](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203) with list and grid, filtering, visible-only playback previews, [Ingest media](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/import) with resumable parts, SRT binding and fixture approval | General media approval, full intake checklist, coverage, stream selection, long recordings and other processing profiles |
| P25 | [Jobs](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/jobs) with activity filters, detail and state-specific actions | Live source controls, lag, retention and recovery timelines |
| P26 | [Search](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/search) with multilingual input, phrase and language controls | Complex clauses, visual references and language validation |
| P27 | Click a matching frame, inspect the reason, ask a bounded question and save a private search | Large result sets, full context recovery and general grounded answers |
| P28 | Open a recording or citation for source playback, stepping and time entry | Proxy and variable-rate playback matrix, audio and stills |
| P29 | In review, click a timeline cue or filter the transcript | Word follow, waveform, long-window navigation and diaries |
| P30 | Refine the test clip's color transition | Track overlays, speaker attribution, masks and corrections |
| P31 | Edit a supplied subtitle, save and undo | Track edits, conflicts, publication lineage and crash recovery |
| P32 | [Graph](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/graph) offers a network, synchronized table, scoped citations and player return | Entity resolution, alias review, verified personal links and private diaries |
| P33 | [Privacy](http://localhost:5173/l/fa751975-dfad-5120-a201-52c78428c203/privacy) shows restrictions and withdrawal for a bound participant | Complete purge, redaction, exports, administration and restore validation |

## Graph controls

The graph reads up to 100 subtitle observations from the current library. A recording contains a timed moment. A moment quotes a subtitle. Identical original text in the same language shares a subtitle node. Names alone never establish a person's identity, presence or speech. Repeated uploads appear as distinct recording IDs, even when their titles match.

- Click a node or focus it and press Enter. Select a line to inspect its cue. The right panel groups linked evidence by source.
- Set **1 hop** for direct neighbors or **2 hops** for the next layer. **All** returns to the full filtered graph. The search box matches text, file names, short recording IDs and timestamps.
- Drag nodes or pan the background. Scroll or use the zoom buttons, center the selected node or reset the layout. Table view provides keyboard access to the same relationships.
- Open a timestamp to seek. **Back to graph** restores the filter and selection within the same workspace. A new session or library starts with an empty selection.

## Branch references

The visual reference was the embedded demo in `main` at `e92a78c`, including `assets/demo.gif` and `Demo Video.mp4`. The layout draws on the sidebar, dashboard and theme switch from `origin/arch-revamp` at `60199d1`, light and dark colors from `origin/revamp` at `0ad826b` and navigation and source context from `new-revamp` at `604e39a`. The demo's indigo selection and gradient wordmark supersede the guide's mint branding. Only the theme preference persists locally across sessions. The application keeps transfer handles in session storage and saves searches on the server only on request.

## Reviewing uncertain results

Search for all terms or enclose a literal subtitle in double quotes. For the demonstration type `When do the subtitles mention "Blue Lantern"?`. A supported answer cites a supplied cue. Open **Why this matched**, check its language and source, then open the timestamp. Compare the neighboring frames and the supplied text. An absent match cannot establish what happened outside the indexed channel.

Use Tab and Shift+Tab to navigate, Enter to search and Shift+Enter to insert a line break. In review, use the frame buttons or comma and period outside text fields and the native player. The generated video changes from black to blue at four seconds. The caption proves what the sidecar says. There is no recorded speech. A reviewer can correct a subtitle and undo that correction. A visual similarity score ranks samples and cannot verify a person's identity.

Diarization edits, masking, individual exclusions and exports are unavailable. Do not ingest personal media or rely on this profile to sanitize a file. On the seeded viewer account, **Privacy** can request withdrawal when a participant binding is current. This restricts the library and schedules cleanup. It does not certify that deletion has completed. Ask the responsible operator to verify cleanup before any reuse.

## Local data boundary

The local web client, API, worker and services use loopback addresses. The search and review paths use the local database, media files and optional local model processes. The browser loads fonts from the application. Dependency installs, image builds and the explicit model fetch contact the relevant public registries. They do not require sending the test recording or search text. Keep the development API, browser server, environment files, decryption key, data directories and backups private. No cloud inference, external export or production identity provider is configured in this demo.
