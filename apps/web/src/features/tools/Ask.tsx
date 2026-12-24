import { useLoad } from "../../api/useLoad";
import { RecordingShelf, recordingSummaries } from "../library/RecordingShelf";
import {
  useLocation,
  useNavigationType,
  useSearchParams,
} from "react-router-dom";
import { useForgetPage, useViewState } from "../../app/ViewHistory";
import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  BookOpen,
  ChevronRight,
  ScanSearch,
  MessagesSquare,
  Captions,
  LoaderCircle,
  History,
} from "lucide-react";
import type { components } from "../../api/generated";
import { post, RequestError } from "../../api/client";
import { Preview } from "../library/Preview";
import { Clip, ClipLink } from "../search/Clip";
import { formatElapsed } from "../review/clock";
import { moment, type ToolProps, type Video } from "./RecordingTool";
import { EvidenceScore, AnswerBasis } from "../search/EvidenceScore";
import { LayerControls, PreviewLayers } from "../search/PreviewTracks";
import { ranked } from "../search/resultOrder";
import { TrackIdentity } from "../search/TrackIdentity";
import "./ask.css";

type Mode = "all" | "visual" | "transcript";
export type Turn = { question: string; scope: Mode; video_id?: string };
type Hit = components["schemas"]["AgentHit"];
type Step = components["schemas"]["AgentStep"];
type Result = components["schemas"]["AgentResult"];
const tools: Record<string, string> = {
  compound: "Voice, topic, face and scene",
  hybrid: "Multimodal search",
  caption: "Transcript search",
  literal: "Exact wording",
  track: "Track lookup",
  visual: "Visual search",
  sequence: "Ordered captions",
  paired: "Scene and speech",
  clarify: "Check the question",
};
const channels: Record<string, string> = {
  compound: "Shared moment",
  frame: "Video frame",
  subtitle: "Transcript",
  ocr: "Screen text",
  object: "Detected object",
  sound: "Sound event",
  face: "Face appearance",
  voice: "Speaker turn",
  mask: "Tracked object",
  scene: "Scene",
  paired: "Frame and caption",
  sequence: "Sequence",
};
const limits: Record<string, string> = {
  shared_samples:
    "An action check needs three frames with both face labels. Too few shared samples were available.",
  motion:
    "An action check needs three measured views of the same face inside the shared clip. Some candidates lack those frames.",
  labels:
    "These are recording-local labels. An overlapping caption and voice turn cannot prove who spoke. Check the face and voice groups if a match is missing.",
  visual: "Visual search is unavailable.",
  multilingual: "Text similarity is unavailable.",
  verifier:
    "The local answer model is unavailable. You can still review matches.",
  rewrite: "An alternate query could not be generated.",
  unindexed: "Some recordings have no current frame index.",
  limited: "Only the highest ranked candidates were reviewed.",
  empty: "No published index is available.",
  clarify:
    "Try one scene, an exact quote or two quoted phrases joined by “then”. Identity, absence and exact counts cannot be established here.",
};
function describe(step: Step) {
  if (step.tool === "retrieve")
    return step.count === 1
      ? "1 candidate clip"
      : step.count + " candidate clips";
  if (step.tool === "correct")
    return step.result === "rewrite"
      ? "Retried with alternate wording"
      : "Retried with a focused term";
  if (step.tool === "context") return "Checked adjacent captions";
  if (step.tool === "verify")
    return (
      (step.result === "supported"
        ? "Evidence accepted"
        : "Insufficient support") +
      " · " +
      step.count +
      " checked"
    );
  return tools[step.result ?? ""] ?? "Reviewed";
}

export function Ask({
  api,
  root,
  memory,
}: ToolProps & { memory: { current: Turn[] } }) {
  const [params, changeSource] = useSearchParams();
  const location = useLocation();
  const navigation = useNavigationType();
  const requested = params.get("source");
  const [history, setHistory] = useState(() =>
    requested === null
      ? memory.current
      : memory.current.filter((t) => (t.video_id ?? "") === requested),
  );
  const [scope, mode] = useViewState<Mode>(
    "Ask.scope",
    history[0]?.scope ?? "all",
  );
  const [source, select] = useViewState(
    "Ask.source",
    requested ?? history[0]?.video_id ?? "",
  );
  const [question, write] = useViewState(
    "Ask.question",
    history[0]?.question ?? "",
  );
  const forget = useForgetPage();
  type Request = Turn & {
    anchor?: Pick<Hit, "video_id" | "cue_id" | "version"> & {
      direction?: "previous" | "next";
    };
  };
  const [submitted, remember] = useViewState<Request | undefined>(
    "Ask.submitted",
    undefined,
  );
  const [result, display] = useState<Result>();
  const [last, title] = useState("");
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const input = useRef<HTMLInputElement | null>(null);
  const { value } = useLoad<{ items: Video[] }>(api, recordingSummaries);
  useEffect(() => {
    if (submitted) void run(submitted, true);
    else if (
      navigation === "PUSH" &&
      location.state?.verifyPair &&
      history[0]?.scope === "all" &&
      history[0].question === question
    )
      void run(history[0], true);
    return () => controller.current?.abort();
  }, []);
  const answer = result?.answer;
  const citation = result?.items.find((h) => h.reference === answer?.citation);
  async function ask(hit?: Hit, direction?: "previous" | "next") {
    const text = direction
      ? direction === "next"
        ? "What was said next?"
        : "What was said just before?"
      : question.trim();
    if (busy || !text) return;
    const sent: Turn = {
      question: text,
      scope: direction ? "transcript" : scope,
      video_id: hit?.video_id || source || undefined,
    };
    await run({
      ...sent,
      anchor: hit
        ? {
            video_id: hit.video_id,
            cue_id: hit.cue_id,
            version: hit.version,
            direction,
          }
        : undefined,
    });
  }
  async function run(sent: Request, returning = false) {
    const text = sent.question;
    const ac = new AbortController();
    controller.current = ac;
    remember(undefined);
    wait(true);
    fail("");
    display(undefined);
    title(text);
    try {
      const data = await api<Result>("/agent/query", {
        ...post(sent),
        signal: ac.signal,
      });
      if (ac.signal.aborted) return;
      remember(sent);
      if (!sent.anchor && !returning) {
        memory.current = [
          sent,
          ...memory.current.filter(
            (t) =>
              t.question !== text ||
              (t.video_id ?? "") !== source ||
              t.scope !== scope,
          ),
        ].slice(0, 6);
        setHistory(
          requested === null
            ? memory.current
            : memory.current.filter((t) => (t.video_id ?? "") === requested),
        );
      }
      display(data);
    } catch (e) {
      if (!ac.signal.aborted)
        fail(
          e instanceof RequestError && e.status === 409
            ? "The source or its permissions changed. Run the question again."
            : e instanceof RequestError && e.status === 422
              ? "Check the ID or question. Try Face ID 1, Voice ID 2 or a full track ID."
              : e instanceof RequestError && e.status === 404
                ? "The recording or the agent service is unavailable. Check the local API and access."
                : "Unable to review this question. Narrow it to a recording and try again.",
        );
    } finally {
      if (!ac.signal.aborted) wait(false);
    }
  }
  function reset() {
    remember(undefined);
    controller.current?.abort();
    wait(false);
    display(undefined);
    fail("");
  }
  function restore(t: Turn) {
    reset();
    write(t.question);
    select(t.video_id ?? "");
    mode(t.scope);
    input.current?.focus();
  }
  const hits = ranked(result?.items ?? []);
  const ordered = citation
    ? [citation, ...hits.filter((h) => h !== citation)]
    : hits;
  const content = (
    <section className="tool ask">
      <header className="row tool-heading">
        <h1>Ask AI</h1>
        <select
          className="end"
          aria-label="Ask about a recording"
          value={source}
          onChange={(e) => {
            reset();
            select(e.target.value);
            if (requested !== null)
              changeSource(
                { source: e.target.value },
                { state: { fresh: true } },
              );
          }}
        >
          <option value="">All recordings</option>
          {source && !value?.items.some((v) => v.id === source) && (
            <option value={source}>Selected recording</option>
          )}
          {value?.items.map((v) => (
            <option key={v.id} value={v.id}>
              {v.title}
            </option>
          ))}
        </select>
      </header>
      {value && (
        <RecordingShelf
          api={api}
          root={root}
          items={value.items}
          source={source}
          all
        />
      )}
      <div className="panel card agent-compose">
        <div className="row agent-modes">
          {(
            [
              ["all", "All media", MessagesSquare],
              ["visual", "Visual matches", ScanSearch],
              ["transcript", "Transcript", Captions],
            ] as const
          ).map(([id, name, Icon]) => (
            <button
              key={id}
              disabled={busy}
              aria-pressed={scope === id}
              onClick={() => {
                mode(id);
                reset();
              }}
            >
              <Icon size={16} />
              {name}
            </button>
          ))}
        </div>
        <form
          className="row tool-query"
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <input
            ref={input}
            dir="auto"
            aria-label="Question"
            value={question}
            disabled={busy}
            onChange={(e) => write(e.target.value)}
            maxLength={4096}
            placeholder={
              scope === "visual"
                ? "Find a blue train crossing a bridge"
                : "What time does the train leave?"
            }
          />
          {busy ? (
            <button type="button" onClick={reset}>
              Stop
            </button>
          ) : (
            <button
              className="primary"
              aria-label="Ask"
              disabled={!question.trim()}
            >
              <ArrowUp size={19} />
            </button>
          )}
        </form>
        {busy ? (
          <p role="status" className="row">
            <LoaderCircle size={16} /> Searching and checking local evidence…
          </p>
        ) : (
          <small>
            Ask checks local sources and can retry weak matches once. Use quotes
            for exact captions. In All media, paste a track ID or try Face ID 1
            or Voice ID 2.
          </small>
        )}
        {error && <p role="alert">{error}</p>}
      </div>
      {result && (
        <article
          className="panel card agent-response"
          aria-label="Answer and sources"
        >
          <h2 dir="auto">{last}</h2>
          {hits.length > 0 && <LayerControls />}
          {answer && citation ? (
            <div className="agent-answer">
              <small>
                {answer.kind === "visual"
                  ? "Local visual interpretation · Qwen3-VL"
                  : citation.channel === "ocr"
                    ? "Recognized screen text"
                    : citation.source === "asr"
                      ? "Automatic transcript"
                      : citation.source === "reviewed"
                        ? "Reviewed correction"
                        : "Caption excerpt"}
              </small>
              <p dir="auto">{answer.text}</p>
              <AnswerBasis info={citation.explanation} />
              <ClipLink
                hit={citation}
                api={api}
                channel={clipChannel(citation)}
                className="row accent"
                to={moment(
                  root,
                  citation.video_id,
                  citation.frame_ms ?? citation.start_ms,
                )}
              >
                <BookOpen size={16} /> [{citation.reference}] {citation.title} ·{" "}
                {formatElapsed(citation.frame_ms ?? citation.start_ms)}{" "}
                <ChevronRight size={15} />
              </ClipLink>
            </div>
          ) : (
            <p role="status">
              {result.strategy === "track" && hits.length
                ? "Indexed appearances and turns in the selected scope. Overlap cannot establish identity."
                : result.strategy === "sequence" && hits.length
                  ? "Ordered captions with a gap of up to 15 seconds."
                  : hits.length
                    ? "No verified answer. Review these suggestions before drawing a conclusion."
                    : "No supported answer in the evidence checked."}
            </p>
          )}
          <div className="row agent-steps" aria-label="Evidence checks">
            {result.steps.map((step, i) => (
              <span key={i}>{describe(step)}</span>
            ))}
          </div>
          {result.limitations.map((key) => (
            <small key={key}>{limits[key] ?? "Coverage is incomplete."}</small>
          ))}
          {hits.length > 0 && (
            <h3>{citation ? "Cited clip" : "Candidate clips"}</h3>
          )}
          {ordered.map((h, i) => (
            <section key={h.reference} className="agent-hit">
              {i === 1 && citation && <h3>Other candidates</h3>}
              <ClipLink
                hit={h}
                api={api}
                channel={clipChannel(h)}
                to={moment(root, h.video_id, h.frame_ms ?? h.start_ms)}
                aria-label={"Review source " + h.reference}
              >
                <Preview
                  api={api}
                  video={h.video_id}
                  at={h.frame_ms ?? h.start_ms}
                />
                <div>
                  <small>
                    [{h.reference}] {channels[h.channel] ?? h.channel} ·{" "}
                    <time>{formatElapsed(h.frame_ms ?? h.start_ms)}</time>
                  </small>
                  <b dir="auto">{h.title}</b>
                  {h.first ? (
                    <p dir="auto">
                      {h.first.label} → {h.then?.label}
                    </p>
                  ) : (
                    <p dir="auto">{h.excerpt ?? h.label}</p>
                  )}
                </div>
              </ClipLink>
              <TrackIdentity
                kind={h.channel}
                id={h.track_id}
                group={h.group_id}
                video={h.video_id}
                original={h.original}
              />
              <EvidenceScore
                info={h.explanation}
                label={h === citation ? "Why this answer" : "Why this clip"}
                link={(ms) => moment(root, h.video_id, ms)}
              />
              <div className="row">
                <Clip api={api} hit={h} channel={clipChannel(h)} />
                {h.cue_id && (
                  <>
                    <button onClick={() => ask(h, "previous")}>
                      Previous line
                    </button>
                    <button onClick={() => ask(h, "next")}>Next line</button>
                  </>
                )}
                <button
                  onClick={() => {
                    reset();
                    select(h.video_id);
                    write("");
                    input.current?.focus();
                  }}
                >
                  Ask about this recording
                </button>
              </div>
            </section>
          ))}
        </article>
      )}
      {!!history.length && (
        <details className="panel card agent-history">
          <summary>
            <History size={16} /> Recent questions
          </summary>
          <small>
            Questions stay in this workspace session. Returning to an answer
            rechecks the current evidence.
          </small>
          {history.map((turn, i) => (
            <button
              key={i}
              disabled={busy}
              onClick={() => restore(turn)}
              dir="auto"
            >
              {turn.question}
            </button>
          ))}
          <button
            disabled={busy}
            onClick={() => {
              forget();
              memory.current = [];
              setHistory([]);
              reset();
              write("");
            }}
          >
            Clear history
          </button>
        </details>
      )}
    </section>
  );
  return <PreviewLayers>{content}</PreviewLayers>;
}

function clipChannel(h: Hit) {
  return h.channel === "frame"
    ? "visual"
    : h.channel === "subtitle"
      ? "transcript"
      : h.label
        ? "tracks"
        : "combined";
}
