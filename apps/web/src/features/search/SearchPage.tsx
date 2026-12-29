import { SearchExamples } from "./SearchExamples";
import { LoaderCircle } from "lucide-react";
import {
  SearchSignal,
  searchIcons,
  searchTypes,
  type SearchType,
} from "./SearchSignal";
import { NearbyScenes, type ReviewScene } from "./NearbyScenes";
import {
  RecordingAccess,
  RecordingShelf,
  recordingSummaries,
} from "../library/RecordingShelf";
import { Link, useLocation, useSearchParams } from "react-router-dom";
import { SearchActivity, useSearchActivity } from "./SearchActivity";
import { AgentEvidence } from "../tools/AgentEvidence";
import type { components } from "../../api/generated";
import {
  useRestoredView,
  useSearchResult,
  useViewState,
} from "../../app/ViewHistory";
import { MeasuredResults, type Measurement } from "./MeasuredResults";
import { SequenceSearch } from "./SequenceSearch";
import "./search.css";
import { TrackResults, type TrackPage } from "./Tracks";
import { Clip, ClipLink, ClipCatalog } from "./Clip";
import { LayerControls, PreviewLayers } from "./PreviewTracks";
import { readContext } from "./clipBounds";
import { AnswerBasis, EvidenceScore } from "./EvidenceScore";
import { relatedSections, type Results } from "./Related";
import { orderedSections, ranked, section } from "./resultOrder";
import { FrameSearch } from "./FrameSearch";
import { VoiceSearch } from "./VoiceSearch";
import {
  useContext,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import Search01Icon from "@hugeicons/core-free-icons/Search01Icon";
import Cancel01Icon from "@hugeicons/core-free-icons/Cancel01Icon";
import Layers01Icon from "@hugeicons/core-free-icons/Layers01Icon";
import SubtitleIcon from "@hugeicons/core-free-icons/SubtitleIcon";
import ArrowUpRight01Icon from "@hugeicons/core-free-icons/ArrowUpRight01Icon";
import PlayCircleIcon from "@hugeicons/core-free-icons/PlayCircleIcon";
import ArrowRight02Icon from "@hugeicons/core-free-icons/ArrowRight02Icon";
import { SavedSearchRow } from "./SavedSearchRow";
import { useNotify } from "../../app/Toasts";
import { Icon } from "../../app/Icon";
import {
  RequestError,
  post,
  type CaptionPreview,
  type Client,
} from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";
type Hit = components["schemas"]["CaptionHit"];
interface Scope {
  query: string;
  language: string;
  mode: string;
  rerank?: boolean;
  video_id?: string | null;
  transcript_only?: boolean;
}
type Recording = components["schemas"]["CatalogSummary"];
function countLabel(count: number, unit: string) {
  return count.toLocaleString() + " " + unit + (count === 1 ? "" : "s");
}
function parsePair(query: string) {
  return /^show "([^"]+)" during "([^"]+)"$/is.exec(query);
}

// Emphasize literal text in the returned cue without interpreting query syntax
// as a pattern or implying that a semantic hit was an exact match.
function captionPattern(query: string) {
  const literal = (
    parsePair(query)?.[2] ??
    /["“]([^"”]+)["”]/u.exec(query)?.[1] ??
    query
  ).trim();
  if (!literal) return;
  return new RegExp(
    "(" + literal.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")",
    "iu",
  );
}
function highlightCaption(text: string, pattern?: RegExp) {
  if (!pattern) return text;
  return text
    .split(pattern)
    .map((part, index) =>
      index % 2 === 0 ? part : <mark key={index}>{part}</mark>,
    );
}
const trackPageSize = 20;
export interface SearchState extends Scope {
  offset?: number;
  limit?: number;
}
interface Saved extends Scope {
  id: string;
}
function sameDefinition(saved: Scope, draft: Scope) {
  return (
    saved.query === draft.query &&
    saved.mode === draft.mode &&
    saved.language === draft.language &&
    (saved.video_id ?? null) === draft.video_id &&
    !!saved.transcript_only === draft.transcript_only &&
    (saved.rerank ?? true) === draft.rerank
  );
}

const analysisNames: Record<string, string> = {
  face: "face tracking",
  voice: "voice separation",
  scene: "scene detection",
  object: "object detection",
  ocr: "screen text",
  sound: "sound detection",
};

function coverageNames(kinds?: string[] | null) {
  return kinds?.map((kind) => analysisNames[kind] ?? kind).join(", ");
}

const heartShape =
  "M12 21C9 18.6 2 14.2 2 8.5a5.5 5.5 0 0 1 10-3.1 5.5 5.5 0 0 1 10 3.1C22 14.2 15 18.6 12 21Z";

function SaveHeart() {
  const clip = useId();
  return (
    <svg
      className="save-heart"
      width="20"
      height="20"
      viewBox="0 0 24 24"
      aria-hidden="true"
    >
      <defs>
        <clipPath id={clip}>
          <path d={heartShape} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${clip})`}>
        <path
          className="heart-wave"
          fill="currentColor"
          d="M0 0q6-4 12 0t12 0t12 0t12 0v26H0Z"
        />
      </g>
      <path
        d={heartShape}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function useModeGlide(tab: SearchType) {
  const group = useRef<HTMLDivElement>(null);
  const previous = useRef<HTMLButtonElement | null>(null);
  useLayoutEffect(() => {
    const from = previous.current;
    const to = group.current?.querySelector<HTMLButtonElement>(
      'button[aria-pressed="true"]',
    );
    if (!to) return;
    previous.current = to;
    if (!from || from === to || !to.offsetWidth) return;
    // Measure both in the current layout. The shelf can move the entire group
    // on a mode change, and on phones the buttons wrap to multiple rows.
    const x = from.offsetLeft - to.offsetLeft;
    const y =
      from.offsetTop + from.offsetHeight - to.offsetTop - to.offsetHeight;
    to.style.setProperty(
      "--glide-from",
      `translate(${x}px,${y}px) scaleX(${from.offsetWidth / to.offsetWidth})`,
    );
  }, [tab]);
  return group;
}
type Result = Pick<
  components["schemas"]["SearchResult"],
  "state" | "run_id" | "answer" | "items" | "citations" | "coverage"
> & {
  next_cursor?: components["schemas"]["MediaSearchResult"]["next_cursor"];
  nearby?: ReviewScene[];
  best_scene?: components["schemas"]["SceneMatch"] | null;
  interpretation?: components["schemas"]["MediaSearchResult"]["interpretation"];
  agent?: components["schemas"]["AgentResult"];
  measure?: Measurement;
  tracks?: TrackPage;
  overlap_clips?: TrackPage;
  named_clips?: TrackPage;
  track_kind?: string;
  retrieval?: Results;
};

// Use the same sort as the cards. Score changes alone need no announcement.
function rankingKeys(result: Result) {
  return [
    ...ranked(result.items).map((cue) => "cue/" + cue.id),
    ...ranked(result.retrieval?.items ?? []).map(
      (scene) =>
        "scene/" +
        (scene.id ?? [scene.video_id, scene.start_ms, scene.end_ms].join("/")),
    ),
  ];
}

// A continuation rechecks the ordered prefix on the server. Keep the first
// answer and its citations together while accumulating each independent list.
function appendPage(previous: Result, page: Result): Result {
  const current = page.retrieval;
  const prior = previous.retrieval;
  const visual = current?.visual;
  return {
    ...page,
    run_id: previous.run_id,
    best_scene: previous.best_scene,
    nearby: previous.nearby,
    answer: previous.answer,
    items: previous.items.concat(page.items),
    citations: previous.citations.concat(page.citations),
    named_clips: page.named_clips
      ? {
          ...page.named_clips,
          items: [
            ...(previous.named_clips?.items ?? []),
            ...page.named_clips.items,
          ],
        }
      : previous.named_clips,
    retrieval: current
      ? {
          ...current,
          comparison: prior?.comparison ?? current.comparison,
          comparison_input: prior?.comparison_input ?? current.comparison_input,
          items: [...(prior?.items ?? []), ...current.items],
          visual: visual
            ? {
                ...visual,
                items: [...(prior?.visual?.items ?? []), ...visual.items],
              }
            : prior?.visual,
        }
      : prior,
  };
}
export function SearchPage({
  api,
  root,
  memory,
  prepareAsk,
}: {
  api: Client;
  root: string;
  memory: { current: SearchState | null };
  prepareAsk: (question: string, video: string, transcript: boolean) => void;
}) {
  const [params, changeSource] = useSearchParams();
  const location = useLocation();
  const { review } = useContext(RecordingAccess);
  const requested = params.get("source");
  const restored = useRestoredView("submitted");
  const [submittedSearch, setSubmittedSearch] =
    useViewState<SearchState | null>(
      "submitted",
      requested === null || (memory.current?.video_id ?? "") === requested
        ? memory.current
        : null,
    );
  const [index, setIndex] = useSearchResult<{
    items: Recording[];
    frames: number;
    cues: number;
  }>("recordings");
  const [video, setVideo] = useViewState(
    "SearchPage.video",
    requested ?? submittedSearch?.video_id ?? "",
  );
  const pair = parsePair(submittedSearch?.query ?? "");
  const [selectedTab, selectTab] = useViewState<SearchType>(
    "SearchPage.tab",
    location.state?.voices
      ? "Voices"
      : pair
        ? "Scene + speech"
        : submittedSearch?.transcript_only
          ? "Transcript"
          : "All media",
  );
  const [mode, setMode] = useViewState(
    "SearchPage.mode",
    submittedSearch?.mode ?? "fast",
  );
  const [rerank, setRerank] = useViewState(
    "SearchPage.rerank",
    submittedSearch?.rerank ?? true,
  );
  // The full scan only supports captions. Remember where it was chosen so
  // Fast restores All media without widening an explicit Transcript search.
  const fromAllMedia = selectedTab === "All media" && mode === "exhaustive";
  const tab = fromAllMedia ? "Transcript" : selectedTab;
  const modeGroup = useModeGlide(tab);
  const combined = tab === "Scene + speech",
    onlyText = tab === "Transcript",
    visual = tab === "Video frames" || tab === "Video clips";
  const [scene, setScene] = useViewState("SearchPage.scene", pair?.[1] ?? "");

  const [saved = [], setSaved] = useSearchResult<Saved[]>("saved");
  const notify = useNotify();
  const savedList = useRef<HTMLDivElement>(null);
  const [gap, setGap] = useState<{
    position: number;
    height: number;
    id: string;
  }>();
  const [notice, setNotice] = useState("");
  const [saving, setSaving] = useState(false);
  const [loadingSaved, setLoadingSaved] = useState(true);
  const [query, setQuery] = useViewState(
    "SearchPage.query",
    pair?.[2] ?? submittedSearch?.query ?? "",
  );
  const searchBox = useRef<HTMLTextAreaElement>(null);
  const trackLookup =
    !onlyText &&
    !combined &&
    /^(?:(?:show\s+)?(?:faces?|voices?|speakers?)(?:\s|[_#:=\-]|$)|[a-f\d]{8}-[a-f\d-]{27}$)/i.test(
      query.trim(),
    );
  const combinedQuery = `show "${scene.trim()}" during "${query.trim()}"`;
  const tooLong = combined && combinedQuery.length > 4096;
  const incomplete =
    !query.trim() ||
    tooLong ||
    (combined && (!scene.trim() || /"/.test(scene + query)));
  const [language, setLanguage] = useViewState(
    "SearchPage.language",
    submittedSearch?.language ?? "",
  );
  const currentScope: Scope = {
    query: combined ? combinedQuery : query,
    video_id: video || null,
    transcript_only: onlyText,
    language,
    mode: onlyText && mode === "accurate" ? "fast" : mode,
    rerank,
  };

  const matchingSave = saved.find((item) => sameDefinition(item, currentScope));
  const [finished, setResponse] = useSearchResult<Result>(
    "matches",
    JSON.stringify(submittedSearch),
  );
  // Provisional rankings belong to the current request only. Back navigation
  // must never restore one as a finished search after an abort or policy error.
  const [provisional, setProvisional] = useState<Result>();
  const response = provisional ?? finished;
  const [early, preview] = useState<CaptionPreview[]>([]);
  const [lookup, setLookup] = useState<Scope | undefined>(
    response ? (submittedSearch ?? undefined) : undefined,
  );
  const [trackOffset, setTrackOffset] = useState(submittedSearch?.offset ?? 0);
  const captionMatch = useMemo(
    () => captionPattern(lookup?.query ?? ""),
    [lookup?.query],
  );
  const activity = useSearchActivity("matches", !!response);
  const [pending, setPending] = useState(false);
  const [ungroup, setUngroup] = useState(false);
  const frameResults = response?.retrieval?.visual;
  const indexing = coverageNames(response?.coverage?.indexing);
  const interrupted = coverageNames(response?.coverage?.needs_attention);
  const currentResults =
    lookup && !pending && sameDefinition(lookup, currentScope);
  const individualFrames = frameResults?.individual_frames ?? ungroup;
  const compact = !!response || pending || tab === "Voices";
  const searching = pending && !provisional;
  const page = useRef<HTMLDivElement>(null);
  // A shortcut on the first visible frame must reach the active field.
  useLayoutEffect(() => {
    function focusQuery(event: KeyboardEvent) {
      if (
        event.key !== "/" ||
        event.defaultPrevented ||
        event.isComposing ||
        event.altKey ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        document.querySelector("dialog[open]") ||
        (event.target instanceof HTMLElement &&
          (event.target.isContentEditable ||
            event.target.closest("input, textarea, select, [role=textbox]")))
      )
        return;
      const field = page.current?.querySelector<HTMLElement>(
        '[aria-keyshortcuts="/"]:enabled',
      );
      if (field) {
        event.preventDefault();
        field.focus();
      }
    }
    document.addEventListener("keydown", focusQuery);
    return () => document.removeEventListener("keydown", focusQuery);
  }, []);
  const startTop = useRef<number | null>(null);
  useLayoutEffect(() => {
    // Anchor the movement to the input as the introduction collapses.
    // Measure once on either side of submission, never on streamed updates.
    const from = startTop.current;
    startTop.current = null;
    const surface = page.current;
    if (!compact || from === null || !surface || !searchBox.current) return;
    const distance = from - searchBox.current.getBoundingClientRect().top;
    if (distance <= 0 || window.scrollY > 0) return;
    surface.style.setProperty("--dock-from", distance + "px");
    surface.dataset.docking = "";
    return () => {
      delete surface.dataset.docking;
      surface.style.removeProperty("--dock-from");
    };
  }, [compact]);
  const [error, setError] = useState("");
  const request = useRef(new AbortController());
  useEffect(() => {
    const controller = new AbortController();
    api<{ items: Recording[] }>(recordingSummaries, {
      signal: controller.signal,
    })
      .then(({ items }) => {
        if (!controller.signal.aborted)
          setIndex({
            items,
            frames: items.reduce((n, item) => n + item.frame_count, 0),
            cues: items.reduce((n, item) => n + item.cue_count, 0),
          });
      })
      .catch(() => {
        if (!controller.signal.aborted) setIndex(undefined);
      });
    api<{ items: Saved[] }>("/saved-searches", { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setSaved(data.items);
      })
      .catch(() => {
        if (!controller.signal.aborted) setNotice("Saved searches unavailable");
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingSaved(false);
      });
    // Only an explicit Find clips action starts a query on navigation.
    // A missing or invalidated snapshot leaves the fields ready for submission.
    if (location.state?.findTrack && !restored && submittedSearch)
      void submit(submittedSearch);
    return () => {
      controller.abort();
      request.current.abort();
    };
  }, []);
  function closeSavedRow(id: string, fromRow: boolean) {
    const list = savedList.current;
    if (!list) return;
    const position = saved.findIndex((entry) => entry.id === id);
    const rows = list.querySelectorAll<HTMLElement>(".saved-row");
    const current = rows[position];
    if (!current) return;
    if (
      fromRow &&
      (document.activeElement === document.body ||
        current.contains(document.activeElement))
    ) {
      const next = rows[position + 1] ?? rows[position - 1];
      (
        next?.querySelector<HTMLButtonElement>(".definition") ??
        searchBox.current
      )?.focus();
    }
    // Discard the definition immediately. Only the empty space animates.
    if (matchMedia("(prefers-reduced-motion: no-preference)").matches) {
      const height =
        rows.length === 1 ? list.offsetHeight : current.offsetHeight;
      setGap({ position, height, id });
    }
  }
  async function changeSaved(remove?: string, fromRow = false) {
    setSaving(true);
    setNotice(remove ? "Removing search…" : "Saving search…");
    try {
      if (remove) {
        await api("/saved-searches/" + remove, { method: "DELETE" });
        closeSavedRow(remove, fromRow);
        setSaved((rows = []) => rows.filter((item) => item.id !== remove));
        notify("saved-search", "Search removed");
      } else {
        const entry = await api<Saved>("/saved-searches", post(currentScope));
        setSaved((rows = []) => [entry, ...rows].slice(0, 100));
        notify("saved-search", "Search saved");
      }
      setNotice("");
    } catch {
      setNotice("Could not update saved searches. Check your query or retry.");
    } finally {
      setSaving(false);
    }
  }
  function loadDefinition(saved: Saved, run: boolean) {
    reset();
    const savedPair = parsePair(saved.query);
    selectTab(
      savedPair
        ? "Scene + speech"
        : saved.transcript_only
          ? "Transcript"
          : "All media",
    );
    setScene(savedPair?.[1] ?? "");

    if (requested !== null) saved = { ...saved, video_id: requested || null };
    setVideo(saved.video_id ?? "");
    setQuery(savedPair?.[2] ?? saved.query);
    setLanguage(saved.language);
    setMode(saved.mode);
    setRerank(saved.rerank ?? true);
    if (run) void submit(saved);
    else requestAnimationFrame(() => searchBox.current?.focus());
  }
  function savedSearches() {
    if (!saved.length && !gap) return null;
    const rows = saved.map((item) => (
      <SavedSearchRow
        key={item.id}
        query={item.query}
        run={() => loadDefinition(item, true)}
        edit={() => loadDefinition(item, false)}
        disabled={loadingSaved || saving}
        remove={() => changeSaved(item.id, true)}
      >
        {item.mode} · {item.language || "All languages"}
        {item.rerank === false && " · Reranker off"}
        {item.video_id &&
          " · " +
            (index?.items.find((v) => v.id === item.video_id)?.title ??
              "One recording")}
        {item.transcript_only && " · Transcript"}
      </SavedSearchRow>
    ));
    if (gap)
      rows.splice(
        gap.position,
        0,
        <div
          key={"gap-" + gap.id}
          aria-hidden="true"
          className="saved-gap"
          style={{ height: gap.height }}
          onAnimationEnd={() => setGap(undefined)}
        />,
      );
    return (
      <div className="saved" ref={savedList}>
        {saved.length > 0 && (
          <h2>
            Saved searches {saving && <span role="status">{notice}</span>}
          </h2>
        )}
        {rows}
      </div>
    );
  }
  function reset() {
    request.current.abort();
    activity.clear();
    memory.current = null;
    setSubmittedSearch(null);
    setLookup(undefined);
    setProvisional(undefined);
    setResponse(undefined);
    preview([]);
    setPending(false);
    setError("");
  }
  const claim = response?.answer?.claims[0];
  const evidence =
    claim &&
    response?.items.find(
      (hit) =>
        claim.citation_ids.includes(hit.id) &&
        hit.excerpt === claim.text &&
        response.citations.some((c) => c.id === hit.id),
    );
  const link = (hit: Hit) =>
    root + "/video/" + hit.video_id + "/review?at=" + hit.start_ms;
  function stopLoading() {
    request.current.abort();
    activity.clear();
    setPending(false);
  }

  function loadMatches(all = false) {
    if (!pending && lookup && finished?.next_cursor) {
      void submit(lookup, 0, submittedSearch?.limit, finished.next_cursor, all);
    }
  }

  async function submit(
    definition = currentScope,
    offset = 0,
    limit = trackPageSize,
    cursor?: string,
    loadAll = false,
    inspect = !!cursor && !!finished?.retrieval?.visual?.individual_frames,
  ) {
    if (definition === currentScope && (incomplete || searching)) return;
    const { query: submitted, language: lang, mode: searchMode } = definition;
    if (!submitted.trim()) return;
    if (
      !compact &&
      definition === currentScope &&
      window.scrollY === 0 &&
      !matchMedia("(prefers-reduced-motion: reduce)").matches
    ) {
      startTop.current = searchBox.current?.getBoundingClientRect().top ?? null;
    }
    request.current.abort();
    const controller = (request.current = new AbortController());
    setLookup({ ...definition, query: submitted, language: lang });
    activity.start(
      definition.transcript_only
        ? "subtitles"
        : parsePair(submitted)
          ? "paired"
          : "all",
    );
    setPending(true);
    setError("");
    setProvisional(undefined);
    let accumulated = cursor ? finished : undefined;
    let firstRanking: string[] | undefined;
    if (!cursor) setResponse(undefined);
    preview([]);
    try {
      for (;;) {
        const data = await api<Result>("/search", {
          ...post({
            query: submitted,
            cursor,
            ...(loadAll && cursor ? { bulk: true } : {}),
            ...(inspect ? { individual_frames: true } : {}),
            mode: searchMode,
            rerank: definition.rerank ?? true,
            offset,
            limit,
            filters: {
              language: lang || null,
              channels: definition.transcript_only ? ["subtitle"] : [],
              video_ids: definition.video_id ? [definition.video_id] : [],
            },
          }),
          onProgress: (step) => {
            if (controller.signal.aborted) return;
            if (step.stage === "restart") {
              firstRanking = undefined;
              preview([]);
              setProvisional(undefined);
            }
            activity.progress(step);
          },
          onCaptions: (items) => {
            if (!cursor && !controller.signal.aborted) preview(items);
          },
          onRanking: (initial) => {
            if (cursor || controller.signal.aborted) return;
            firstRanking = rankingKeys(initial);
            preview([]);
            setProvisional(initial);
          },
          signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        accumulated = accumulated ? appendPage(accumulated, data) : data;
        setResponse(accumulated);
        if (loadAll && data.next_cursor && data.next_cursor !== cursor) {
          cursor = data.next_cursor;
          continue;
        }
        const frames =
          data.retrieval?.visual?.frame_count ?? data.retrieval?.joint?.frames;
        const coverage = [
          data.agent
            ? data.agent.answer
              ? data.agent.strategy === "visual"
                ? countLabel(data.agent.items.length, "verified clip")
                : "Source checked"
              : data.agent.state === "insufficient"
                ? data.agent.items.length || data.agent.alternatives?.length
                  ? "Unverified clips"
                  : "Insufficient evidence"
                : "Candidate clips"
            : searchMode === "accurate"
              ? "Direct lookup · no agent review"
              : "",
          !data.agent &&
          !data.measure &&
          !data.tracks &&
          accumulated.items.length
            ? countLabel(accumulated.items.length, "transcript cue") + " loaded"
            : "",
          frames !== undefined
            ? frames.toLocaleString() + " frames compared"
            : "",
          data.state === "partial" ? "Partial coverage" : "",
        ].filter(Boolean);
        const finalRanking = firstRanking && rankingKeys(data);
        activity.finish(
          coverage.join(" · "),
          firstRanking &&
            finalRanking &&
            (finalRanking.length !== firstRanking.length ||
              firstRanking.some((key, i) => finalRanking[i] !== key)),
        );
        setTrackOffset(offset);
        memory.current = {
          ...definition,
          offset,
          limit,
          query: submitted,
          language: lang,
          mode: searchMode,
        };
        setSubmittedSearch(memory.current);
        break;
      }
    } catch (e) {
      if (!controller.signal.aborted) {
        activity.finish();
        if (
          cursor &&
          e instanceof RequestError &&
          [401, 403, 409].includes(e.status)
        ) {
          setResponse(undefined);
          setError(
            "The library or search results changed. Search again for current matches.",
          );
        } else if (e instanceof RequestError && e.status === 422) {
          // A rejected mode fails before the event stream opens. Invalid
          // query syntax arrives as an error event from the active search.
          if (searchMode === "accurate" && e.beforeSearch) {
            setError(
              "The server didn’t accept Accurate mode. Restart the API after updating, then run this search again.",
            );
          } else if (
            /^(?:show\s+)?(?:faces?|voices?|speakers?)/i.test(submitted.trim())
          ) {
            setError(
              "Select All media and enter a track number or a complete ID. Try Face ID 1 or Voice ID 2.",
            );
          } else {
            setError(e.message);
          }
        } else {
          setError((e as Error).message);
        }
      }
    } finally {
      if (!controller.signal.aborted) {
        preview([]);
        setProvisional(undefined);
        setPending(false);
      }
    }
  }
  const [context] = useState(readContext);
  const scoped = video ? "?source=" + encodeURIComponent(video) : "";
  const selected = video
    ? index?.items.find((item) => item.id === video)
    : undefined;
  const scopeCount = video ? (selected ? 1 : 0) : (index?.items.length ?? 0);
  const scopeLabel =
    scopeCount && index
      ? [
          countLabel(scopeCount, "recording"),
          !onlyText &&
            countLabel(selected?.frame_count ?? index.frames, "indexed frame"),
          countLabel(selected?.cue_count ?? index.cues, "transcript cue"),
        ]
          .filter(Boolean)
          .join(" · ")
      : undefined;

  const verifyPair = Boolean(
    response?.retrieval?.person?.pair &&
    response.retrieval.person.visual &&
    response.retrieval.person.channels.includes("face") &&
    !response.retrieval.missing.includes("visual"),
  );
  const sections = [];
  if (response && !response.measure && !response.tracks && !response.agent) {
    // At equal confidence, lead with the query-aware ranking. Exact
    // matches and verified answers still come first across all sections.
    let transcripts = response.items;
    if (lookup && !onlyText && response.retrieval) {
      const related = relatedSections({
        api,
        root,
        result: response.retrieval,
        individualFrames,
        language: lookup.language,
      });
      sections.push(...related.sections);
      // Keep an answer's primary citation and direct transcript-only results.
      const scenesByCue = new Map<string, typeof related.scenes>();
      for (const scene of related.scenes) {
        if (!scene.cue_id) continue;
        const matches = scenesByCue.get(scene.cue_id);
        if (matches) matches.push(scene);
        else scenesByCue.set(scene.cue_id, [scene]);
      }
      transcripts = response.items.filter(
        (hit) =>
          hit === evidence ||
          !scenesByCue
            .get(hit.id)
            ?.some(
              (scene) =>
                scene.video_id === hit.video_id &&
                scene.excerpt === hit.excerpt &&
                scene.start_ms === hit.start_ms &&
                scene.end_ms === hit.end_ms &&
                (scene.explanation?.confidence ?? -1) >=
                  (hit.explanation?.confidence ?? -1),
            ),
      );
    }
    const named = response.named_clips;
    const person = response.retrieval?.person;
    const overlap = response.overlap_clips;
    if (named)
      sections.push(
        section("named", named.items, (items, first) => (
          <section aria-label="Named tracks">
            <h2>
              {person ? (
                <>
                  Full tracks for <bdi>{person.label}</bdi>
                </>
              ) : (
                <>Clips named {lookup?.query}</>
              )}
            </h2>
            <TrackResults api={api} root={root} page={{ ...named, items }} />
            {first && named.more && !response.next_cursor && (
              <p>
                For more clips, search for “face named”, “voice named” or
                “object named” followed by the name.
              </p>
            )}
          </section>
        )),
      );
    if (
      !response.retrieval?.constrained &&
      (transcripts.length > 0 || response.items.length === 0) &&
      (!person || response.items.length > 0)
    )
      sections.push(
        section("transcript", transcripts, (items, first) => (
          <>
            {!onlyText && <h2>Transcript matches</h2>}
            {evidence && items.includes(evidence) && (
              <section className="answer" aria-label="Subtitle evidence">
                <h2 className="row">
                  <Icon icon={SubtitleIcon} size={20} />
                  Subtitle evidence
                </h2>
                <blockquote
                  className="source-quote"
                  dir="auto"
                  lang={evidence.language}
                >
                  {highlightCaption(evidence.excerpt, captionMatch)}
                </blockquote>
                <AnswerBasis info={evidence.explanation} />
                <ClipLink
                  hit={evidence}
                  api={api}
                  channel="transcript"
                  className="citation"
                  to={link(evidence)}
                >
                  <Icon icon={PlayCircleIcon} size={15} /> {evidence.title}{" "}
                  <time className="timecode">
                    {formatElapsed(evidence.start_ms)}
                  </time>
                </ClipLink>
                <small>
                  This is the start of the subtitle cue. Speech timing is
                  unverified.
                </small>
              </section>
            )}
            {first && (
              <p role="status">
                {response.items.length
                  ? response.state === "partial"
                    ? response.coverage?.matching_cues
                      ? `Showing ${response.items.length} of ${response.coverage.matching_cues} matching cues`
                      : response.next_cursor
                        ? `${response.items.length} matching cues loaded`
                        : "Partial results"
                    : response.items.length +
                      (response.items.length === 1 ? " moment" : " moments")
                  : response.state === "insufficient_evidence"
                    ? "Subtitles alone cannot establish that. Try a quoted phrase or ask when the subtitles mention it."
                    : "No literal transcript match."}
              </p>
            )}
            <div className="matches">
              {items.map((hit) => (
                <article className="panel match-card" key={hit.id}>
                  <ClipLink
                    hit={hit}
                    api={api}
                    channel="transcript"
                    to={link(hit)}
                  >
                    <span className="play-moment-label">Play moment in </span>
                    <Preview api={api} video={hit.video_id} at={hit.start_ms} />
                    <div className="row">
                      <Icon icon={SubtitleIcon} size={17} />
                      <h2 dir="auto">{hit.title}</h2>
                    </div>
                    <time className="timecode">
                      at {formatElapsed(hit.start_ms)} –{" "}
                      {formatElapsed(hit.end_ms)}
                    </time>
                  </ClipLink>
                  <p className="excerpt" dir="auto" lang={hit.language}>
                    {highlightCaption(hit.excerpt, captionMatch)}
                  </p>
                  <Clip api={api} hit={hit} channel="transcript" />
                  <EvidenceScore
                    info={hit.explanation}
                    label="Why this matched"
                  >
                    <p>
                      {hit.edited && "Reviewed edit of "}
                      {response.citations
                        .find((c) => c.id === hit.id)
                        ?.method.startsWith("whisper")
                        ? "Automatic transcript"
                        : "SRT sidecar"}{" "}
                      · {hit.language} · Cue timing ·{" "}
                      {response.citations.find((c) => c.id === hit.id)?.method}
                    </p>
                  </EvidenceScore>
                </article>
              ))}
            </div>
          </>
        )),
      );
    if (overlap)
      sections.push(
        section("overlap", overlap.items, (items, first) => (
          <section aria-label="Overlapping tracks">
            <div className="row">
              <h2>Tracks at matching moments</h2>
              {first && overlap.more && (
                <div className="row end">
                  <Link to={root + "/people" + scoped}>Faces &amp; voices</Link>
                  <Link to={root + "/tracking" + scoped}>
                    Tracking &amp; masks
                  </Link>
                </div>
              )}
            </div>
            <small>
              These clips overlap a matching frame or caption. Speaker identity
              is unknown.
            </small>
            <TrackResults api={api} root={root} page={{ ...overlap, items }} />
          </section>
        )),
      );
  }
  const shelf = index && (
    <RecordingShelf
      api={api}
      root={root}
      source={video}
      items={index.items}
      voices={tab === "Voices"}
      all
    />
  );
  const specialist = visual || tab === "Sequence" || tab === "Voices";
  const results = (
    <div ref={page} className={compact ? "search-page showing" : "search-page"}>
      <div className="search-intro">
        <div>
          <h1 className="search-heading">
            Find moments
            <SearchSignal key={tab} mode={tab} />
          </h1>
          {index &&
            !video &&
            !onlyText &&
            tab !== "Voices" &&
            !pending &&
            !response && (
              <p className="index-summary">
                {countLabel(index.frames, "indexed video frame")} ·{" "}
                {countLabel(index.cues, "transcript cue")}
                {" · "}
                <Link className="accent" to={root + "/player"}>
                  Inspect index
                </Link>
              </p>
            )}
        </div>
        {(!!index?.items.length || !!video) && (
          <label className="recording-filter">
            <Icon icon={Layers01Icon} size={17} />
            <select
              aria-label="Recording"
              value={video}
              onChange={(e) => {
                if (e.target.value === video) return;
                reset();
                setVideo(e.target.value);
                if (requested !== null)
                  changeSource(
                    { source: e.target.value },
                    { state: { fresh: true, voices: tab === "Voices" } },
                  );
              }}
            >
              <option value="">All recordings</option>
              {video && !index?.items.some((v) => v.id === video) && (
                <option value={video}>
                  Selected recording outside this list
                </option>
              )}
              {index?.items.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.title}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      {specialist && shelf}
      <div
        ref={modeGroup}
        className="search-modes"
        role="group"
        aria-label="Search type"
      >
        {searchTypes.map((t) => (
          <button
            key={t}
            aria-pressed={t === tab}
            onClick={() => {
              if (t === tab) return;
              reset();
              if (t === "All media" || t === "Scene + speech") {
                if (mode === "exhaustive") setMode("fast");
              } else if (mode === "accurate") setMode("fast");
              selectTab(t);
            }}
          >
            <Icon icon={searchIcons[t]} size={18} />
            {t}
          </button>
        ))}
        {review && (
          <Link className="track-link" to={root + "/people" + scoped}>
            Faces &amp; voices <Icon icon={ArrowUpRight01Icon} size={15} />
          </Link>
        )}
      </div>
      {specialist && <LayerControls />}
      {tab === "Voices" ? (
        <VoiceSearch key={video} video={video} api={api} root={root} />
      ) : tab === "Sequence" ? (
        <SequenceSearch key={video} video={video} api={api} root={root} />
      ) : visual ? (
        <FrameSearch
          key={tab + video}
          clips={tab === "Video clips"}
          api={api}
          root={root}
          initial={query}
          video={video}
        />
      ) : (
        <>
          <form
            className="composer"
            role="search"
            aria-label="Find moments"
            onChange={reset}
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            {combined && (
              <>
                <div className="search-field paired">
                  <Icon icon={Search01Icon} size={21} />
                  <input
                    dir="auto"
                    aria-label="Scene description"
                    maxLength={420}
                    placeholder="What was on screen? e.g. a blue train"
                    value={scene}
                    onChange={(e) => setScene(e.target.value)}
                  />
                </div>
                <p className="paired-hint">
                  Rank frames inside captions containing these exact words.
                  Leave out quotation marks.
                </p>
              </>
            )}
            <div className="search-field">
              <Icon icon={Search01Icon} size={21} />
              <textarea
                ref={searchBox}
                aria-keyshortcuts="/"
                autoComplete="off"
                dir="auto"
                aria-label={
                  combined
                    ? "Spoken words"
                    : onlyText
                      ? "Search subtitles"
                      : "Search subtitles and video frames"
                }
                placeholder={
                  combined
                    ? "Exact words in the transcript"
                    : onlyText
                      ? "Find words in transcripts"
                      : "Search words, objects, sounds or moments"
                }
                maxLength={4096}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  ) {
                    e.preventDefault();
                    submit();
                  }
                }}
              />
              {query ? (
                <button
                  className="icon-button clear-query"
                  type="button"
                  aria-label={
                    combined ? "Clear transcript phrase" : "Clear query"
                  }
                  title={combined ? "Clear transcript phrase" : "Clear query"}
                  onClick={() => {
                    reset();
                    setQuery("");
                    searchBox.current?.focus();
                  }}
                >
                  <Icon icon={Cancel01Icon} size={18} />
                </button>
              ) : (
                <kbd aria-hidden="true">/</kbd>
              )}
              <button
                className="primary"
                title="Find moments"
                aria-label="Find moments"
                aria-busy={searching}
                disabled={searching || incomplete}
              >
                <span>{searching ? "Searching…" : "Find moments"}</span>
                <i className="swap-glyph" aria-hidden="true">
                  <Icon icon={ArrowRight02Icon} size={18} />
                  <LoaderCircle size={18} />
                </i>
              </button>
            </div>
            {tooLong && (
              <p role="alert">
                Shorten the scene or spoken words by{" "}
                {combinedQuery.length - 4096} characters.
              </p>
            )}
            <div className="row filters">
              <select
                aria-label="Mode"
                aria-describedby={
                  tab === "All media" || combined ? "preset-help" : undefined
                }
                value={mode}
                onChange={(e) => setMode(e.target.value)}
              >
                <option value="fast">Fast</option>
                {(selectedTab === "All media" || combined) && (
                  <option value="accurate">Accurate</option>
                )}
                {!combined && (
                  <option value="exhaustive">
                    All matching transcript cues
                  </option>
                )}
              </select>
              <select
                aria-label="Subtitle language"
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
              >
                <option value="">All languages</option>
                <option value="und">Unspecified</option>
                <option value="en">English</option>
                <option value="ta">தமிழ்</option>
                <option value="ar">العربية</option>
              </select>
              <label
                className="rerank-option"
                title="Reorder close matches using additional evidence. Turning this off keeps the initial ranking and any Accurate source checks."
              >
                <input
                  type="checkbox"
                  role="switch"
                  checked={rerank}
                  onChange={(event) => setRerank(event.target.checked)}
                />
                Reranker
              </label>
              <small>
                {response?.agent
                  ? "Evidence review"
                  : response?.retrieval?.person
                    ? "Reviewed labels"
                    : response?.retrieval?.joint
                      ? "Voice + face + scene"
                      : trackLookup
                        ? "Track lookup"
                        : combined
                          ? "Same time"
                          : /^".+"$/s.test(query.trim())
                            ? "Exact phrase"
                            : query.trim().endsWith("?")
                              ? "Question"
                              : "All terms"}
              </small>
              <button
                className="end save-search"
                type="button"
                disabled={loadingSaved || saving || incomplete}
                aria-pressed={!!matchingSave}
                aria-busy={saving}
                title={
                  matchingSave
                    ? "Remove this saved search"
                    : "Save this search and its filters"
                }
                onClick={() => changeSaved(matchingSave?.id)}
              >
                <SaveHeart />
                {matchingSave ? "Unsave search" : "Save search"}
              </button>
            </div>
            {(tab === "All media" || combined) && (
              <p className="preset-help" id="preset-help">
                {mode === "accurate"
                  ? "Check scenes, transcripts, face and voice labels, and sounds. Accurate shows verified scenes first and can retry once. Exact filters stay fixed."
                  : "Rank indexed evidence quickly. Choose Accurate for an extra source check."}
              </p>
            )}
            {currentScope.mode === "exhaustive" && (
              <p className="paired-hint" role="status">
                This preset checks every matching transcript cue and shows{" "}
                {trackPageSize} results per page.
                {fromAllMedia && " Fast returns to All media."}
              </p>
            )}
          </form>
          <SearchActivity
            key={activity.run?.started}
            run={activity.run}
            scope={scopeLabel}
            stop={() => {
              if (finished?.next_cursor) stopLoading();
              else reset();
              searchBox.current?.focus();
            }}
            failed={!!error}
          />
          {shelf}
          {!combined && !response && !pending && !error && (
            <SearchExamples
              transcriptOnly={onlyText}
              onChoose={(sample) => {
                reset();
                setQuery(sample);
                requestAnimationFrame(() => {
                  const input = searchBox.current;
                  if (!input || input.value !== sample) return;
                  input.focus();
                  if (sample.includes(" ID "))
                    input.setSelectionRange(sample.length - 1, sample.length);
                });
              }}
            />
          )}
          {notice && (!saving || !saved.length) && (
            <p role="status">{notice}</p>
          )}
          {savedSearches()}
          {review && !provisional && (indexing || interrupted) && (
            <section className="search-coverage" aria-label="Incomplete index">
              <div role="status">
                <strong>
                  Some analyses were unfinished when you searched.
                </strong>
                {indexing && <div>Still indexing {indexing}.</div>}
                {interrupted && <div>Check jobs for {interrupted}.</div>}
              </div>
              <div className="row">
                <Link className="accent" to={root + "/jobs"}>
                  Inspect jobs
                </Link>
                {currentResults && (
                  <button type="button" onClick={() => void submit()}>
                    Refresh matches
                  </button>
                )}
              </div>
            </section>
          )}
          {currentResults &&
            lookup &&
            lookup.mode === "fast" &&
            !onlyText &&
            !!frameResults?.items.length &&
            (response?.interpretation === "appearance" ||
              response?.interpretation === "motion") && (
              <div className="search-coverage">
                <span>
                  Visual similarity can include lookalikes. Check the leading
                  clips against your description.
                </span>
                <button
                  type="button"
                  onClick={() => {
                    setMode("accurate");
                    void submit({ ...lookup, mode: "accurate" });
                  }}
                >
                  Check scenes in Accurate
                </button>
              </div>
            )}
          {response && <LayerControls />}
          {response?.interpretation === "unavailable" && (
            <p role="status">
              Local query interpretation was unavailable. Showing indexed
              evidence.
            </p>
          )}
          {(response?.best_scene || !!response?.nearby?.length) && (
            <NearbyScenes
              hits={response.nearby ?? []}
              best={response.best_scene}
              api={api}
              root={root}
              key={response.run_id ?? lookup?.query}
            />
          )}
          {response?.agent && lookup && (
            <AgentEvidence
              api={api}
              root={root}
              result={response.agent}
              hasScene={!!response.best_scene}
              last={lookup.query}
              reviewFast={() => {
                setMode("fast");
                void submit({ ...lookup, mode: "fast" });
              }}
            />
          )}
          {response?.measure && lookup && (
            <MeasuredResults
              api={api}
              root={root}
              result={response.measure}
              offset={trackOffset}
              onPage={(offset) => submit(lookup, offset)}
              pageSize={trackPageSize}
            />
          )}
          {lookup &&
            response &&
            !response.measure &&
            !lookup.language &&
            lookup.mode === "fast" && (
              <Link
                className="row accent"
                to={root + "/agent" + scoped}
                state={{ fresh: true, verifyPair }}
                onClick={() => {
                  prepareAsk(
                    lookup.query,
                    lookup.video_id ?? "",
                    !!lookup.transcript_only,
                  );
                }}
              >
                <Icon icon={Search01Icon} size={15} />{" "}
                {verifyPair
                  ? "Verify scene with Ask AI"
                  : "Review this search with Ask AI"}
              </Link>
            )}
          {lookup &&
            !onlyText &&
            response &&
            !response.measure &&
            !response.tracks &&
            !response.agent &&
            !response.retrieval && (
              <p>
                No visual results were returned.{" "}
                <button onClick={() => selectTab("Video frames")}>
                  Search the video frames
                </button>
              </p>
            )}
          {provisional && (
            <p role="status">
              You can play these results now. Qwen3-VL is comparing close
              matches and may change their order.
            </p>
          )}
          {pending && early.length > 0 && (
            <section
              aria-label="Early transcript matches"
              className="early-matches"
            >
              <h2>
                <Icon icon={SubtitleIcon} size={17} />
                Transcript matches so far
              </h2>
              <small>
                Ranking is still in progress. Playable clips will appear when it
                finishes.
              </small>
              {early.map((hit) => (
                <div key={hit.id}>
                  <time>{formatElapsed(hit.start_ms)}</time>
                  <b dir="auto">{hit.title}</b>
                  <span dir="auto">
                    {highlightCaption(hit.excerpt, captionMatch)}
                  </span>
                </div>
              ))}
            </section>
          )}
          {error && <p role="alert">{error}</p>}
          {response?.tracks && (
            <section>
              <div className="row">
                <h2>
                  {response.track_kind === "sound"
                    ? "Sound events"
                    : response.track_kind === "object"
                      ? "Detected objects"
                      : response.track_kind === "ocr"
                        ? "On-screen text"
                        : response.track_kind === "scene"
                          ? "Video scenes"
                          : response.track_kind === "mask"
                            ? "Tracked objects"
                            : response.track_kind === "voice"
                              ? "Speech turns"
                              : response.track_kind === "track"
                                ? "Track clips"
                                : "Face appearances"}
                </h2>
                <Link
                  className="end"
                  to={
                    response.track_kind === "ocr" ||
                    response.track_kind === "object" ||
                    response.track_kind === "sound" ||
                    response.track_kind === "scene" ||
                    response.track_kind === "mask"
                      ? root +
                        "/tracking" +
                        (lookup?.video_id ? "?source=" + lookup.video_id : "")
                      : root +
                        "/people?kind=" +
                        response.track_kind +
                        (lookup?.video_id
                          ? "&source=" + encodeURIComponent(lookup.video_id)
                          : "")
                  }
                >
                  Browse and index tracks{" "}
                  <Icon icon={ArrowUpRight01Icon} size={16} />
                </Link>
              </div>
              <small>
                Labels and numbers are local to a recording. Overlapping
                captions are context only.{" "}
                {["face", "voice", "track"].includes(
                  response.track_kind ?? "",
                ) &&
                  "Select a recording for a number, or paste a full track ID to find just that track."}
                {response.track_kind === "object" &&
                  "Filter by category with detected objects with clock."}
                {response.track_kind === "sound" &&
                  "Filter by sound with sounds with music."}
                {response.track_kind === "ocr" && (
                  <>
                    Sampled frames can miss text. Filter with{" "}
                    <b>screen text with STOP</b>.
                  </>
                )}
                {response.track_kind === "mask" && (
                  <>
                    Filter by name with a query like{" "}
                    <b>object named backpack</b>.
                  </>
                )}
              </small>
              {lookup && (trackOffset > 0 || response.tracks.more) && (
                <nav className="row" aria-label="Track result pages">
                  <button
                    disabled={!trackOffset}
                    onClick={() =>
                      submit(lookup, Math.max(0, trackOffset - trackPageSize))
                    }
                  >
                    Previous clips
                  </button>
                  <span>Page {1 + trackOffset / trackPageSize}</span>
                  <button
                    disabled={!response.tracks.more}
                    onClick={() => submit(lookup, trackOffset + trackPageSize)}
                  >
                    Next clips
                  </button>
                </nav>
              )}
              <TrackResults api={api} root={root} page={response.tracks} />
            </section>
          )}
          {lookup &&
            frameResults &&
            !response?.retrieval?.constrained &&
            (frameResults.individual_frames == null
              ? frameResults.items.length > 1
              : lookup.mode === "fast" && frameResults.frame_count > 0) && (
              <>
                <label className="row">
                  <input
                    type="checkbox"
                    checked={individualFrames}
                    disabled={pending}
                    onChange={(e) => {
                      if (frameResults.individual_frames == null)
                        setUngroup(e.target.checked);
                      else
                        void submit(
                          lookup,
                          0,
                          submittedSearch?.limit,
                          undefined,
                          false,
                          e.target.checked,
                        );
                    }}
                  />
                  Show individual frames
                </label>
                {frameResults.individual_frames && (
                  <small role="status">
                    {frameResults.items.length} of {frameResults.frame_count}{" "}
                    indexed frames loaded, including weak similarities.
                  </small>
                )}
              </>
            )}
          {orderedSections(sections, response?.run_id ?? lookup?.query)}
          {lookup && finished?.next_cursor && (
            <nav className="row" aria-label="More search results">
              <button
                type="button"
                disabled={pending}
                onClick={() => loadMatches()}
              >
                Load more matches
              </button>
              <button
                type="button"
                disabled={pending}
                onClick={() => loadMatches(true)}
              >
                Load all matches
              </button>
              {pending && (
                <button type="button" onClick={stopLoading}>
                  Stop loading
                </button>
              )}
            </nav>
          )}
          {response?.next_cursor === undefined &&
            lookup?.mode === "fast" &&
            response?.retrieval?.has_more &&
            response.retrieval.items.some(({ matches }) =>
              Object.keys(matches).some((channel) => channel !== "frame"),
            ) &&
            response.retrieval.items.length < 100 && (
              <button
                disabled={pending}
                onClick={() => void submit(lookup, 0, 100)}
              >
                {response.retrieval.person?.pair
                  ? "Show more shared moments"
                  : "Show more ranked moments"}
              </button>
            )}
        </>
      )}
    </div>
  );
  return (
    <ClipCatalog.Provider value={{ recordings: index?.items, context }}>
      <PreviewLayers>{results}</PreviewLayers>
    </ClipCatalog.Provider>
  );
}
