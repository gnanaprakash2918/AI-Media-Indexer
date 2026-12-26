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
  ScanSearch,
  MessagesSquare,
  Captions,
  LoaderCircle,
  History,
} from "lucide-react";
import type { components } from "../../api/generated";
import { post, RequestError } from "../../api/client";
import type { ToolProps, Video } from "./RecordingTool";
import { PreviewLayers } from "../search/PreviewTracks";
import { AgentEvidence } from "./AgentEvidence";
import "./ask.css";

type Mode = "all" | "visual" | "transcript";
export type Turn = { question: string; scope: Mode; video_id?: string };
type Hit = components["schemas"]["AgentHit"];
type Result = components["schemas"]["AgentResult"];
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
        <AgentEvidence
          api={api}
          root={root}
          result={result}
          last={last}
          ask={ask}
          follow={(id) => {
            reset();
            select(id);
            write("");
            input.current?.focus();
          }}
        />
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
