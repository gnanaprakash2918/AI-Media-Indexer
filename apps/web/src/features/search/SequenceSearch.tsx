import { SearchActivity, useSearchActivity } from "./SearchActivity";
import { ranked } from "./resultOrder";
import { useSearchResult, useViewState } from "../../app/ViewHistory";
import { useState, useRef, useEffect } from "react";
import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import { post, type Client } from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";
import { Clip, ClipLink } from "./Clip";
import { EvidenceScore, type Explanation } from "./EvidenceScore";

const channels = {
  frame: "Video frame",
  subtitle: "Transcript",
  ocr: "Screen text",
  object: "Detected object",
  sound: "Sound event",
  mask: "Tracked object",
  face: "Face name, number or ID",
  voice: "Voice name, number or ID",
};
type Step = { channel: keyof typeof channels; query: string };
type Point = { at: number; label: string };
interface Hit {
  explanation?: Explanation;
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  first: Point;
  then: Point;
}
interface Result {
  items: Hit[];
  partial: boolean;
  visual: boolean;
}

function Field({
  label,
  step,
  change,
}: {
  label: string;
  step: Step;
  change: (s: Step) => void;
}) {
  const track = step.channel === "voice" || step.channel === "face";
  return (
    <label className="sequence-field">
      <b>{label}</b>
      <select
        aria-label={label + " channel"}
        value={step.channel}
        onChange={(e) =>
          change({ channel: e.target.value as Step["channel"], query: "" })
        }
      >
        {Object.entries(channels).map(([id, title]) => (
          <option key={id} value={id}>
            {title}
          </option>
        ))}
      </select>
      <input
        required
        aria-label={label + " description"}
        maxLength={track ? 64 : 160}
        dir="auto"
        placeholder={
          track
            ? "Name, number or full ID"
            : step.channel === "frame"
              ? "Describe a scene"
              : "Words to find"
        }
        value={step.query}
        onChange={(e) => change({ ...step, query: e.target.value })}
      />
    </label>
  );
}

export function SequenceSearch({
  api,
  root,
  video,
}: {
  api: Client;
  root: string;
  video: string;
}) {
  const [first, start] = useViewState<Step>("SequenceSearch.first" + video, {
    channel: "frame",
    query: "",
  });
  const [then, finish] = useViewState<Step>("SequenceSearch.then" + video, {
    channel: "frame",
    query: "",
  });
  const [gap, delay] = useViewState("SequenceSearch.gap" + video, 15000);
  const [result, show] = useSearchResult<Result>(
    "sequence",
    JSON.stringify([video, first, then, gap]),
  );
  const activity = useSearchActivity("sequence", !!result);
  const [pending, wait] = useState(false);
  const [error, warn] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const [submitted, remember] = useViewState(
    "sequence.submitted" + video,
    false,
  );
  useEffect(() => {
    if (submitted && !result) void submit();
    return () => controller.current?.abort();
  }, []);
  function reset() {
    activity.clear();
    remember(false);
    controller.current?.abort();
    wait(false);
    show(undefined);
    warn(false);
  }
  async function submit() {
    reset();
    remember(true);
    const request = (controller.current = new AbortController());
    activity.start("sequence");
    wait(true);
    try {
      const data = await api<Result>("/search/sequence", {
        ...post({ first, then, gap_ms: gap, video_id: video || null }),
        signal: request.signal,
      });
      if (!request.signal.aborted) {
        activity.finish();
        show(data);
      }
    } catch {
      if (!request.signal.aborted) {
        remember(false);
        activity.finish();
        warn(true);
      }
    } finally {
      if (!request.signal.aborted) wait(false);
    }
  }
  return (
    <>
      <form
        className="composer sequence"
        onChange={reset}
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <Field label="First" step={first} change={start} />
        <Field label="Then" step={then} change={finish} />
        <div className="row">
          <label>
            Within{" "}
            <select
              aria-label="Maximum gap"
              value={gap}
              onChange={(e) => delay(+e.target.value)}
            >
              {[5, 15, 30, 60].map((s) => (
                <option key={s} value={s * 1000}>
                  {s} seconds
                </option>
              ))}
            </select>
          </label>
          <button
            className="primary end"
            disabled={pending || !first.query.trim() || !then.query.trim()}
          >
            Find sequences <ArrowRight size={16} />
          </button>
        </div>
        <small>
          Both steps must occur in order in one recording. Face and voice names
          and numbers belong to that recording. Use a saved name, an original
          number or a full track ID.
        </small>
        <SearchActivity
          key={activity.run?.started}
          run={activity.run}
          stop={reset}
          failed={error}
        />
        {error && (
          <p role="alert">
            Check the selected channels and use distinct scene descriptions.
          </p>
        )}
      </form>
      {result && (
        <section aria-label="Sequence matches">
          <p role="status">
            {result.items.length
              ? result.items.length + " suggested sequences"
              : "No ordered matches in the available index."}{" "}
            {result.partial &&
              "Coverage is partial. Some indexes are missing or the track limit was reached."}{" "}
            {result.visual && "Review visual suggestions in the clip."}
          </p>
          <div className="cards">
            {ranked(result.items).map((hit) => (
              <article key={hit.video_id + hit.start_ms} className="panel card">
                <ClipLink
                  api={api}
                  hit={hit}
                  to={
                    root +
                    "/video/" +
                    hit.video_id +
                    "/review?at=" +
                    hit.start_ms
                  }
                >
                  <h2 dir="auto">{hit.title}</h2>
                </ClipLink>
                <div className="sequence-pair">
                  {[hit.first, hit.then].map((point, i) => (
                    <Link
                      key={i}
                      to={
                        root +
                        "/video/" +
                        hit.video_id +
                        "/review?at=" +
                        point.at
                      }
                    >
                      <Preview api={api} video={hit.video_id} at={point.at} />
                      <small>
                        {i ? "Then" : "First"} · {formatElapsed(point.at)}
                      </small>
                      <p dir="auto">{point.label}</p>
                    </Link>
                  ))}
                </div>
                <EvidenceScore info={hit.explanation} />
                <Clip api={api} hit={hit} />
              </article>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
