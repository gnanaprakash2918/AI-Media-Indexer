import { useEffect, useId, useState } from "react";
import { useSearchResult } from "../../app/ViewHistory";
import {
  AudioLines,
  Captions,
  ChevronDown,
  CircleCheck,
  Clock3,
  Combine,
  Eye,
  Fingerprint,
  Focus,
  Images,
  Layers,
  ListOrdered,
  RefreshCw,
  ShieldCheck,
  Split,
  ScanFace,
  ScanText,
  Search,
  Speech,
  Square,
  Tags,
  TextSearch,
  Video,
} from "lucide-react";
import type { SearchStep } from "../../api/client";
import "./activity.css";

const stages = {
  restart: [
    RefreshCw,
    "Refreshing results",
    "The index changed during search. Checking the current recordings again.",
  ],
  agent_plan: [
    Split,
    "Choosing a search method",
    "Matching the request to label, caption or scene search.",
  ],
  agent_retrieve: [
    Search,
    "Finding candidates",
    "Searching within the selected recordings and filters.",
  ],
  agent_sources: [
    Fingerprint,
    "Opening the sources",
    "Checking that each candidate is current and accessible.",
  ],
  agent_verify: [
    ShieldCheck,
    "Checking the evidence",
    "Comparing the original request with the retrieved sources.",
  ],
  agent_correct: [
    RefreshCw,
    "Revisiting the search",
    "Looking for better wording while keeping your constraints.",
  ],
  agent_done: [
    CircleCheck,
    "Preparing results",
    "Preparing the results and their source references.",
  ],
  subtitles: [
    Captions,
    "Searching transcripts",
    "Looking for the words you entered in timed captions.",
  ],
  ocr: [
    ScanText,
    "Reading on-screen text",
    "Checking words indexed from signs, titles and other visible text.",
  ],
  sound: [
    AudioLines,
    "Checking sounds",
    "Looking for matching audio events in the sound index.",
  ],
  object: [
    Tags,
    "Checking objects",
    "Comparing your terms with detected object labels.",
  ],
  mask: [
    Focus,
    "Checking tracked objects",
    "Looking up names attached to object masks.",
  ],
  face: [
    ScanFace,
    "Checking face labels",
    "Looking for matching names on saved face tracks.",
  ],
  voice: [
    Speech,
    "Checking voice labels",
    "Looking for matching names on saved speech turns.",
  ],
  visual_query: [
    Eye,
    "Preparing visual search",
    "Encoding the scene description for comparison with video frames.",
  ],
  text_query: [
    TextSearch,
    "Preparing semantic search",
    "Encoding your words to find related phrases across languages.",
  ],
  compare: [
    Layers,
    "Comparing frames and captions",
    "Looking for similar scenes and related speech.",
  ],
  clips: [
    Video,
    "Checking actions in video clips",
    "Comparing your description with short clips, then checking the strongest candidates across several frames.",
  ],
  frames: [
    Images,
    "Comparing video frames",
    "Matching your description to indexed images with SigLIP 2.",
  ],
  semantic: [
    TextSearch,
    "Comparing caption meanings",
    "Finding speech related to your query, even when the wording differs.",
  ],
  fusion: [
    Combine,
    "Combining evidence",
    "Joining matches that point to the same moments in a recording.",
  ],
  rerank: [
    ListOrdered,
    "Reranking matches",
    "Checking which candidates best fit the full query.",
  ],
  overlap: [
    Clock3,
    "Checking nearby tracks",
    "Finding track intervals that overlap the matching moments.",
  ],
  tracks: [
    Fingerprint,
    "Finding track clips",
    "Looking up matching appearances or events in the selected recordings.",
  ],
  joint: [
    Layers,
    "Matching people and scenes",
    "Looking for speech, face tracks and visuals that occur together.",
  ],
  measure: [
    Clock3,
    "Measuring occurrences",
    "Checking indexed intervals for your count or timing request.",
  ],
  sequence: [
    Video,
    "Checking event order",
    "Looking for both events in one recording within your chosen time gap.",
  ],
  all: [
    Search,
    "Searching the media index",
    "Waiting for matches from the selected recordings.",
  ],
  paired: [
    Combine,
    "Matching scene and speech",
    "Looking for a scene during the exact words you entered.",
  ],
} as const;
type Stage = keyof typeof stages;
interface Run {
  started: number;
  initial: Stage;
  steps: SearchStep[];
  ended?: number;
  summary?: string;
  rankingUpdated?: boolean;
}
export function useSearchActivity(slot: string, completed: boolean) {
  const [run, set] = useSearchResult<Run>(slot + ".activity", "", completed);
  function start(initial: Stage) {
    set({ started: performance.now(), initial, steps: [] });
  }
  function progress(step: SearchStep) {
    if (!Object.hasOwn(stages, step.stage)) return;
    set((previous) =>
      previous && !previous.ended
        ? { ...previous, steps: [...previous.steps, step].slice(-32) }
        : previous,
    );
  }
  function finish(summary?: string, rankingUpdated = false) {
    const ended = performance.now();
    set(
      (previous) => previous && { ...previous, ended, summary, rankingUpdated },
    );
  }
  return { run, start, progress, finish, clear: () => set(undefined) };
}
function seconds(ms: number) {
  return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(1) + " s";
}

function EvidenceFlow({ stage, retry }: { stage: Stage; retry: boolean }) {
  const phase =
    stage === "agent_correct"
      ? "correct"
      : stage === "agent_verify" || stage === "agent_done"
        ? "verify"
        : stage === "agent_sources"
          ? "sources"
          : stage === "agent_plan"
            ? "plan"
            : "retrieve";
  // The join and the return path illustrate the operation in progress.
  // Only server events advance it. Timing is indeterminate.
  return (
    <div className="evidence-flow" data-phase={phase} aria-hidden="true">
      <svg viewBox="0 0 360 54" fill="none">
        {[
          "M8 8 H88 C122 8 124 27 158 27 H194",
          "M8 27 H194",
          "M8 46 H88 C122 46 124 27 158 27 H194",
        ].map((d, i) => (
          <g key={d} className={"feed feed-" + i}>
            <path d={d} opacity=".32" />
            <path d={d} pathLength={100} className="moving-signal" />
          </g>
        ))}
        <path d="M198 27 H338" stroke="var(--outline)" />
        {Array.from({ length: 5 }, (_, i) => (
          <rect
            key={i}
            x={200 + i * 23}
            y={17}
            width={18}
            height={20}
            rx={3}
            className="review-frame"
            style={{ animationDelay: i * 0.19 + "s" }}
          />
        ))}
        <path
          className="return-rail"
          d="M339 39 Q339 50 322 50 H195 Q177 50 177 33 L172 39 M177 33 L182 39"
        />
        <circle cx="339" cy="27" r="11" className="lens" />
        <path d="M347 35 L354 42" stroke="var(--accent)" strokeWidth={3} />
      </svg>
      <span>
        {retry
          ? "Second pass"
          : phase === "correct"
            ? "Query revision"
            : "First pass"}
      </span>
    </div>
  );
}

// An indeterminate graphic. The actual stage and elapsed time stay in the status.
// Keep the waveform stationary and move one light across the whole strip.
const waveform = Array.from({ length: 144 }, (_, i) => {
  const envelope = Math.abs(Math.sin(i * 0.153) * Math.cos(i * 0.062));
  const amplitude = 1 + Math.round(envelope * (9 + 6 * Math.cos(i * 1.52)));
  return `M${i * 5 + 2.5} ${20 - amplitude}v${2 * amplitude}`;
}).join("");

function SearchSignal() {
  const id = useId();
  return (
    <div className="activity-wave" aria-hidden="true">
      <svg viewBox="0 0 720 40" preserveAspectRatio="none">
        <defs>
          <mask
            id={id + "-bars"}
            maskUnits="userSpaceOnUse"
            x="0"
            y="0"
            width="720"
            height="40"
          >
            <path
              d={waveform}
              stroke="white"
              strokeWidth="3"
              strokeLinecap="round"
            />
          </mask>
          <linearGradient id={id + "-light"}>
            <stop offset="14%" stopColor="var(--violet)" stopOpacity="0" />
            <stop offset="34%" stopColor="var(--violet)" />
            <stop offset="44%" stopColor="var(--blue)" />
            <stop offset="50%" stopColor="var(--mint)" />
            <stop offset="57%" stopColor="var(--mint)" stopOpacity="0" />
          </linearGradient>
        </defs>
        <g mask={`url(#${id}-bars)`}>
          <rect width="720" height="40" fill="currentColor" opacity=".46" />
          <rect
            className="signal-light"
            width="720"
            height="40"
            fill={`url(#${id}-light)`}
          />
        </g>
      </svg>
    </div>
  );
}

function Timer({ started }: { started: number }) {
  const [now, tick] = useState(performance.now());
  useEffect(() => {
    const interval = window.setInterval(() => tick(performance.now()), 200);
    return () => window.clearInterval(interval);
  }, []);
  return (
    <span className="activity-time" aria-hidden="true">
      {(Math.max(0, now - started) / 1000).toFixed(1)} s
    </span>
  );
}
export function SearchActivity({
  run,
  stop,
  scope,
  failed = false,
}: {
  run?: Run;
  stop: () => void;
  scope?: string;
  failed?: boolean;
}) {
  const [expanded, expand] = useState(false);
  if (!run) return null;
  const current = run.steps.at(-1);
  const [Icon, title, description] =
    stages[current ? (current.stage as Stage) : run.initial];
  const live = run.ended === undefined;
  const complete = !live && !failed;
  const showLog = !!run.steps.length;
  const label = failed ? "Search interrupted" : "Search activity";
  const heading = (
    <>
      <svg
        className={complete ? "activity-complete" : undefined}
        viewBox="0 0 24 24"
        width="18"
        height="18"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <circle cx="12" cy="12" r="10" />
        <path
          d={
            complete
              ? "M6 12 L8 14 L10 16 L13 13 L16 10 L18 8"
              : "M2 12 L6 12 L9 4 L15 20 L18 12 L22 12"
          }
        />
      </svg>
      <b>{label}</b>
      {showLog && (
        <span>
          {run.steps.length} {run.steps.length === 1 ? "step" : "steps"}
        </span>
      )}
      {live && showLog && (
        <span className="activity-trail" aria-hidden="true">
          {run.steps.slice(-4).map((step, i, recent) => {
            const [Glyph, name] = stages[step.stage as Stage];
            return (
              <span key={run.steps.length - recent.length + i} title={name}>
                <Glyph size={15} />
              </span>
            );
          })}
        </span>
      )}
      <span className="activity-summary" aria-live="polite" aria-atomic="true">
        {complete && run.rankingUpdated && (
          <>
            <strong>Ranking updated</strong>{" "}
          </>
        )}
        {complete && run.summary}
      </span>
      {!live && (
        <span className="activity-time">
          {seconds(run.ended! - run.started)}
        </span>
      )}
      {showLog && <ChevronDown size={16} aria-hidden="true" />}
    </>
  );
  return (
    <section
      className={"search-activity" + (live ? " is-running" : "")}
      aria-label="Search activity"
    >
      {showLog ? (
        <button
          type="button"
          className="activity-heading"
          aria-expanded={expanded}
          onClick={() => expand(!expanded)}
        >
          {heading}
        </button>
      ) : (
        <div className="activity-heading">{heading}</div>
      )}
      {live && (
        <div className="activity-current">
          <div className="activity-icon" aria-hidden="true">
            <Icon key={current?.stage ?? run.initial} size={23} />
          </div>
          <div role="status" aria-atomic="true">
            <strong>{title}</strong>
            <span>{description}</span>
          </div>
          <div className="activity-controls">
            <Timer started={run.started} />
            <button type="button" onClick={stop} aria-label="Stop search">
              <Square size={11} fill="currentColor" /> Stop
            </button>
          </div>
          {scope && <div className="activity-scope">{scope}</div>}
          {run.steps.some((step) => step.stage === "agent_plan") && current ? (
            <EvidenceFlow
              stage={current.stage as Stage}
              retry={run.steps.some(
                (step, i) =>
                  step.stage === "agent_correct" && i < run.steps.length - 1,
              )}
            />
          ) : (
            <SearchSignal />
          )}
        </div>
      )}
      {showLog && expanded && (
        <ol className="activity-log" aria-label="Steps in order">
          {run.steps.map((step, index) => {
            const [Glyph, name] = stages[step.stage as Stage];
            return (
              <li
                key={index}
                aria-current={live && step === current ? "step" : undefined}
              >
                <Glyph size={15} aria-hidden="true" />
                <span>{name}</span>
                <span className="activity-time">
                  +{seconds(step.elapsed_ms)}
                </span>
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
