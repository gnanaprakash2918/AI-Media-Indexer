import { CatalogShelf } from "../library/RecordingShelf";
import { useSearchParams } from "react-router-dom";
import { useViewState } from "../../app/ViewHistory";
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Activity,
  ArrowLeft,
  ArrowUpRight,
  Check,
  ChevronRight,
  CircleAlert,
  Clock3,
  Film,
  LoaderCircle,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  X,
} from "lucide-react";
import { post, type Client, RequestError } from "../../api/client";
import { formatElapsed } from "../review/clock";
import { Preview } from "../library/Preview";
import { labels } from "./Recovery";
import { duration, JobSummary, outputUnits } from "./JobSummary";
import "./jobs.css";

export interface Job {
  parent_job_id?: string;
  timing?: {
    queue_ms: number | null;
    previous_ms: number | null;
    steps: { step: string; duration_ms: number }[];
  };
  analyses?: Job[];
  other_stages?: Job[];
  planned?: string[];
  measurement?: {
    unit: string;
    count: number;
    position: number;
    total: number;
  } | null;
  id: string;
  revision: number;
  state: string;
  interrupted?: boolean;
  stage: string;
  attempts: number;
  title?: string;
  video_id?: string;
  size?: number;
  duration_ms?: number;
  step?: string;
  cue_count?: number;
  frame_count?: number;
  clip_count?: number | null;
  created_at: string;
  started_at?: string;
  finished_at?: string;
}
const controls: Record<string, string[]> = {
  paused: ["resume", "cancel"],
  ready: ["pause", "cancel"],
  running: ["pause", "cancel"],
  retry_wait: ["pause", "cancel"],
  failed: ["retry", "cancel"],
};
const icons = { pause: Pause, resume: Play, cancel: X, retry: RotateCcw };
const filters: Record<string, string[]> = {
  All: [],
  Active: ["ready", "running", "retry_wait"],
  Paused: ["paused"],
  "Needs attention": ["failed"],
  Finished: ["committed", "cancelled"],
};
function jobLabel(job: Job) {
  if (
    [
      "transcribe",
      "playback",
      "subtitle",
      "reindex",
      "embeddings",
      "frames",
    ].includes(job.stage)
  ) {
    if (job.state === "running" && job.step === "job.clips")
      return "Indexing video clips";
    if (job.state === "running" && job.step === "job.frames")
      return "Indexing video frames with SigLIP 2";
    if (job.state === "committed" && job.frame_count) {
      const title =
        job.stage === "frames" || !job.cue_count
          ? "Video index"
          : "Video and transcript index";
      return (
        title +
        " · " +
        job.frame_count.toLocaleString() +
        " frames" +
        (job.clip_count
          ? " · " + job.clip_count.toLocaleString() + " clips"
          : "")
      );
    }
  }
  return labels[job.stage] ?? job.stage;
}
function elapsed(j: Job) {
  if (!j.started_at || (!j.finished_at && j.state !== "running")) return "—";
  const ms = Math.max(
    0,
    (j.finished_at ? Date.parse(j.finished_at) : Date.now()) -
      Date.parse(j.started_at),
  );
  return j.finished_at ? duration(ms) : formatElapsed(ms).slice(0, -4);
}
function when(value: string) {
  return new Date(value).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  });
}
function Badge({ state }: { state: string }) {
  const Icon =
    state === "committed"
      ? Check
      : state === "running"
        ? LoaderCircle
        : state === "paused"
          ? Pause
          : state === "failed"
            ? CircleAlert
            : Clock3;
  return (
    <span className={"job-badge " + state}>
      <Icon size={15} />
      <span>{state.replace("_", " ")}</span>
    </span>
  );
}
const activeWork: Record<string, string> = {
  face: "YuNet · Locating faces and linking appearances",
  voice: "Pyannote + 3D-Speaker · Separating speech turns",
  object: "YOLOX · Detecting and tracking objects",
  sound: "Zipformer · Classifying audio windows",
  scene: "Measuring visual changes and shot boundaries",
  ocr: "RapidOCR · Reading text on screen",
  mask: "SAM 2.1 · Following the selected region",
  transcribe: "Whisper · Detecting language and transcribing audio",
  reindex: "Whisper · Rebuilding timed speech",
  subtitle: "Checking caption timing and text",
  playback: "Checking media streams",
};
function activity(row: Job) {
  if (row.interrupted) return "Worker interrupted · Resume indexing";
  if (row.state === "ready") return "Waiting for an analysis slot";
  if (row.state === "retry_wait") return "Waiting to retry";
  if (row.state === "failed") return "Stopped · Resume to retry this stage";
  if (row.state !== "running") return row.state;
  if (row.step === "job.saving") return "Saving the playable copy";
  if (row.step === "job.timeline") return "Building the timeline";
  if (row.step === "job.clips") return "Encoding overlapping four-second clips";
  if (row.stage === "embeddings" && row.step === "job.preparing")
    return "Checking the saved recording";
  if (row.step === "job.clustering")
    return row.stage === "face"
      ? "Grouping matching face appearances"
      : "Grouping similar speaker turns";
  return row.step === "job.preparing"
    ? "Preparing a playable copy"
    : row.step === "job.publishing"
      ? "Saving results and updating search"
      : row.step === "job.frames"
        ? "SigLIP 2 · Encoding motion, cuts and timed samples"
        : row.step === "job.embedding"
          ? "BGE-M3 · Encoding transcript cues"
          : (activeWork[row.stage] ?? jobLabel(row));
}
const progressUnits: Record<string, string> = {
  "job.frames": "frames",
  "job.clips": "clips",
  "job.embedding": "embeddings",
};
function LiveProgress({ job }: { job: Job }) {
  const m = job.measurement;
  const measured =
    m &&
    m.total > 0 &&
    (job.step === "job.analyzing" || m.unit === progressUnits[job.step ?? ""]);
  return (
    <div className="live-index">
      <div className="row">
        <b>{activity(job)}</b>
        <small className="end">{elapsed(job)}</small>
      </div>
      {measured ? (
        <>
          <progress
            aria-label="Current stage progress"
            max={m.total}
            value={m.position}
          />
          <div className="row">
            <small>
              {m.count.toLocaleString()} {m.unit}
              {["object", "ocr", "sound", "face", "voice"].includes(job.stage)
                ? " in this batch"
                : ""}
            </small>
            <small className="end">
              {m.unit === "embeddings"
                ? m.position + " / " + m.total
                : formatElapsed(m.position).slice(0, -4) +
                  " / " +
                  formatElapsed(m.total).slice(0, -4)}
            </small>
          </div>
        </>
      ) : (
        <progress aria-label="Stage running" />
      )}
    </div>
  );
}
function AnalysisCard({ job, root }: { job: Job; root: string }) {
  const unit = outputUnits[job.stage];
  return (
    <Link className={"work-stage " + job.state} to={root + "/jobs/" + job.id}>
      <div className="row">
        <strong>{labels[job.stage] ?? job.stage}</strong>
        <small className="end">
          {job.state === "committed" ? "Complete" : job.state.replace("_", " ")}{" "}
          →
        </small>
      </div>
      {job.state === "running" ? (
        <LiveProgress job={job} />
      ) : (
        <small>
          {job.state === "committed"
            ? (unit
                ? (job.cue_count ?? 0).toLocaleString() + " " + unit
                : "Queued " + when(job.created_at)) +
              " · " +
              elapsed(job)
            : activity(job)}
        </small>
      )}
    </Link>
  );
}

function Details({
  item: j,
  root,
  api,
  children,
}: {
  item: Job;
  root: string;
  api: Client;
  children: React.ReactNode;
}) {
  const complete = j.state === "committed";
  const tracking = [
    "voice",
    "face",
    "mask",
    "scene",
    "ocr",
    "object",
    "sound",
  ].includes(j.stage);
  const tasks = j.analyses ?? [];
  const finished = tasks.filter((t) => t.state === "committed").length;
  const blocked = tasks.some((t) =>
    ["failed", "cancelled", "paused"].includes(t.state),
  );
  const clips =
    !tracking &&
    (j.step === "job.clips" ||
      (complete ? !!j.clip_count : j.clip_count != null));
  const vision =
    !tracking &&
    (clips ||
      !!j.frame_count ||
      j.step === "job.frames" ||
      j.stage === "frames");
  const steps = [
    ["Upload verified", "Recording and permissions checked"],
    j.stage === "embeddings" || j.stage === "frames"
      ? ["Check saved media", "Use the existing library copy"]
      : ["Prepare playback", "Check streams and preserve audio"],
    [
      j.step === "job.embedding"
        ? "BGE-M3 transcript index"
        : (labels[j.stage] ?? "Process recording"),
      j.stage === "mask"
        ? "Segment selected pixels on each measured frame"
        : j.stage === "sound"
          ? "Classify sounds in overlapping audio windows"
          : j.stage === "object"
            ? "Track detected objects across sampled video frames"
            : j.stage === "ocr"
              ? "Read visible text in sampled video frames"
              : j.stage === "scene"
                ? "Measure cuts in the reviewed video"
                : tracking
                  ? j.stage === "face"
                    ? "Locate visible faces and separate observations at cuts"
                    : "Separate local voices and mark uncertain turns"
                  : j.stage === "embeddings"
                    ? "Keep the current transcript and manual corrections"
                    : j.step === "job.embedding"
                      ? "Encoding transcript cues for multilingual search"
                      : j.stage === "transcribe" || j.stage === "reindex"
                        ? "Detect speech and align captions"
                        : j.stage === "subtitle"
                          ? "Read and time supplied captions"
                          : "Prepare the video for review",
    ],
    ...(vision
      ? [
          [
            "SigLIP 2 visual index",
            complete && j.frame_count
              ? j.frame_count + " frames indexed"
              : "Encoding periodic samples and scene changes",
          ],
        ]
      : []),
    ...(clips
      ? [
          [
            "Video clip index",
            complete && j.clip_count
              ? j.clip_count.toLocaleString() + " clips indexed"
              : "Index actions across consecutive frames",
          ],
        ]
      : []),
    ["Publish to library", "Make the recording available for review"],
  ];
  const stage = complete
    ? steps.length
    : j.step === "job.publishing" || j.step === "job.timeline"
      ? steps.length - 1
      : j.step === "job.clips"
        ? 4
        : j.step === "job.frames"
          ? 3
          : [
                "job.analyzing",
                "job.embedding",
                "job.saving",
                "job.clustering",
              ].includes(j.step ?? "")
            ? 2
            : 1;
  const open = ["mask", "scene", "ocr", "sound", "object"].includes(j.stage)
    ? root +
      "/tracking?source=" +
      j.video_id +
      (j.stage === "mask" ? "&track=" + j.id : "")
    : tracking
      ? root + "/people?kind=" + j.stage + "&source=" + j.video_id
      : root + "/video/" + j.video_id + "/review";
  return (
    <>
      <article className="panel card job-focus">
        <div className="job-cover">
          {complete && j.video_id ? (
            <Link to={open} aria-label="Play indexed recording">
              <Preview
                api={api}
                video={j.video_id}
                at={Math.floor((j.duration_ms ?? 0) / 2)}
              />
            </Link>
          ) : (
            <Film size={34} />
          )}
        </div>
        <div className="job-name">
          <Badge state={j.state} />
          <h2>{j.title ?? labels[j.stage] ?? j.stage}</h2>
          <small>
            {j.duration_ms
              ? formatElapsed(j.duration_ms).slice(0, -4) + " · "
              : ""}
            {j.size ? (j.size / 1048576).toFixed(1) + " MB · " : ""}
            {jobLabel(j)}
          </small>
        </div>
        <div className="row">
          {complete && j.video_id && (
            <Link to={open} className="primary">
              {tracking ? "Browse clips" : "Open recording"}{" "}
              <ArrowUpRight size={17} />
            </Link>
          )}
          {children}
        </div>
      </article>
      <div className="job-body">
        <section className="panel card" aria-labelledby="job-progress">
          <h2 className="row" id="job-progress">
            <Activity size={19} className="accent" />{" "}
            {complete || j.state === "failed"
              ? "Job summary"
              : "Indexing progress"}
          </h2>
          {j.parent_job_id && (
            <Link className="run-link" to={root + "/jobs/" + j.parent_job_id}>
              View full job summary <ArrowUpRight size={15} />
            </Link>
          )}
          {j.state === "running" && <LiveProgress job={j} />}
          {!!j.planned?.length && (
            <div className="job-plan">
              <small>After the core index is ready</small>
              <div className="row">
                {j.planned.map((k) => (
                  <span key={k}>{labels[k] ?? k}</span>
                ))}
              </div>
            </div>
          )}
          {complete || j.state === "failed" ? (
            <JobSummary job={j} root={root} />
          ) : (
            <ol className="steps">
              {steps.map(([title, note], i) => {
                const done = i < stage,
                  current = i === stage;
                const Icon = done
                  ? Check
                  : current && j.state === "running"
                    ? LoaderCircle
                    : current && j.state === "failed"
                      ? CircleAlert
                      : current && j.state === "paused"
                        ? Pause
                        : Clock3;
                return (
                  <li
                    key={title}
                    className={done ? "done" : current ? "current" : ""}
                  >
                    <span>
                      <Icon size={16} />
                    </span>
                    <div>
                      <b>{title}</b>
                      <small>
                        {current && j.state === "failed"
                          ? "Processing stopped. Check the recording and retry."
                          : note}
                      </small>
                    </div>
                    {done && <small>Done</small>}
                  </li>
                );
              })}
            </ol>
          )}
          {finished < tasks.length && (
            <div className="analysis-jobs">
              <h3>Multimodal indexing</h3>
              <p role="status">
                {finished} of {tasks.length} analyses complete ·{" "}
                {blocked
                  ? "Needs attention"
                  : finished === tasks.length
                    ? "All selected streams processed"
                    : "Core index ready, more results pending"}
              </p>
              <progress
                aria-label="Analysis progress"
                value={finished}
                max={tasks.length}
                style={{ width: "100%" }}
              />
              <div className="row work-summary">
                <span>
                  {tasks.filter((t) => t.state === "running").length} running
                </span>
                <span>
                  {
                    tasks.filter((t) =>
                      ["ready", "retry_wait"].includes(t.state),
                    ).length
                  }{" "}
                  queued
                </span>
                <span>{finished} complete</span>
              </div>
              {tasks.map((child) => (
                <AnalysisCard key={child.id} job={child} root={root} />
              ))}
            </div>
          )}
        </section>
        <aside className="panel card">
          <h2 className="row">
            <Clock3 size={18} className="accent" />{" "}
            {tasks.length ? "Core job details" : "Run details"}
          </h2>
          <dl>
            {[
              ["Queued", when(j.created_at)],
              [
                j.attempts > 1 ? "Latest start" : "Started",
                j.started_at ? when(j.started_at) : "Waiting",
              ],
              [
                complete ? "Completed" : "Stopped",
                j.finished_at ? when(j.finished_at) : "—",
              ],
              [
                j.attempts > 1 ? "Latest attempt" : "Processing time",
                elapsed(j),
              ],
              ["Attempts", String(j.attempts)],
              [
                tracking ? "Analysis results" : "Transcript cues",
                String(j.cue_count ?? "—"),
              ],
              ...(!tracking
                ? [["Current indexed frames", String(j.frame_count ?? "—")]]
                : []),
              ...(!tracking && j.clip_count != null
                ? [["Current indexed clips", j.clip_count.toLocaleString()]]
                : []),
              ["Job ID", j.id.slice(0, 8)],
            ].map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          {!!j.other_stages?.length && (
            <div className="analysis-jobs">
              <h3>Also on this recording</h3>
              {j.other_stages.map((row) => (
                <AnalysisCard key={row.id} job={row} root={root} />
              ))}
            </div>
          )}
        </aside>
      </div>
    </>
  );
}
type RecordingWork = {
  key: string;
  title: string;
  current: Job[];
  previous: Job[];
};

function groupRecordings(rows: Job[]) {
  const groups = new Map<string, RecordingWork>();
  // A filename can be reused. Restricted or unattached jobs have no safe join key.
  for (const row of rows) {
    const key = row.video_id ? "video:" + row.video_id : "job:" + row.id;
    const group: RecordingWork = groups.get(key) ?? {
      key,
      title: row.title ?? labels[row.stage] ?? row.stage,
      current: [],
      previous: [],
    };
    // The list is newest first. Older runs remain inspectable, but a replaced
    // failure must not keep a successful re-index in the attention tab forever.
    const superseded =
      row.stage !== "mask" &&
      ["committed", "failed", "cancelled"].includes(row.state) &&
      group.current.some((other) => other.stage === row.stage);
    (superseded ? group.previous : group.current).push(row);
    groups.set(key, group);
  }
  return [...groups.values()];
}

function inTab(group: RecordingWork, name: string) {
  if (name === "All") return true;
  const matches = (row: Job) => filters[name].includes(row.state);
  return name === "Finished"
    ? group.current.every(matches)
    : group.current.some(matches);
}

const priorities = [
  "failed",
  "running",
  "paused",
  "retry_wait",
  "ready",
  "cancelled",
  "committed",
];

function RecordingRow({
  group,
  root,
  expanded,
  toggle,
  buttons,
}: {
  group: RecordingWork;
  root: string;
  expanded: boolean;
  toggle: () => void;
  buttons: (row: Job) => React.ReactNode;
}) {
  const { current, previous } = group;
  const [showPrevious, togglePrevious] = useViewState(
    "jobs.previous." + group.key,
    false,
  );
  const lead =
    priorities
      .map((state) => current.find((row) => row.state === state))
      .find(Boolean) ?? current[0];
  const finished = current.filter((row) => row.state === "committed").length;
  const working = current.filter((row) => row.state === "running");
  const stageName = labels[lead.stage] ?? lead.stage;
  const summary =
    working.length > 1
      ? working.map((row) => labels[row.stage] ?? row.stage).join(" · ")
      : lead.state === "running"
        ? activity(lead)
        : lead.state === "committed"
          ? current.length === 1
            ? jobLabel(lead)
            : "All stages complete"
          : stageName + " · " + activity(lead);
  const renderStage = (row: Job) => (
    <div key={row.id} className="queue-stage">
      <Link to={root + "/jobs/" + row.id}>
        <span className={"stage-mark " + row.state} />
        <div>
          <strong>{labels[row.stage] ?? row.stage}</strong>
          {row.state === "running" ? (
            <LiveProgress job={row} />
          ) : (
            <small>
              {row.finished_at && row.started_at
                ? elapsed(row) +
                  (row.attempts > 1 ? " last attempt · " : " processing · ")
                : null}
              {row.state === "committed" &&
              row.frame_count &&
              ![
                "face",
                "voice",
                "sound",
                "scene",
                "mask",
                "object",
                "ocr",
              ].includes(row.stage)
                ? jobLabel(row) + " · "
                : null}
              {when(row.created_at)}
              {row.attempts > 1 ? " · " + row.attempts + " attempts" : ""}
            </small>
          )}
        </div>
        <Badge state={row.state} />
        <ChevronRight size={15} />
      </Link>
      <div className="row stage-actions">{buttons(row)}</div>
    </div>
  );
  return (
    <article className="recording-work">
      <button
        className="recording-summary"
        aria-expanded={expanded}
        onClick={toggle}
      >
        <span className="kind">
          <Film size={20} />
        </span>
        <span className="work-title">
          <strong dir="auto">{group.title}</strong>
          <small>{summary}</small>
        </span>
        <span className="work-meter">
          <span>
            {finished} of {current.length}{" "}
            {current.length === 1 ? "stage" : "stages"} complete
          </span>
          <progress
            aria-label="Completed stages"
            value={finished}
            max={current.length}
          />
        </span>
        <Badge state={lead.state} />
        <ChevronRight className="work-chevron" size={17} />
      </button>
      {expanded && (
        <section
          className="queue-stages"
          aria-label={"Stages for " + group.title}
        >
          {current.map(renderStage)}
          {previous.length > 0 && (
            <details
              open={showPrevious}
              onToggle={(event) => togglePrevious(event.currentTarget.open)}
            >
              <summary>Previous runs ({previous.length})</summary>
              {previous.map(renderStage)}
            </details>
          )}
        </section>
      )}
    </article>
  );
}

const pageSize = 20;
export function Queue({
  api,
  root,
  snapshot,
}: {
  api: Client;
  root: string;
  snapshot: number;
}) {
  const { job } = useParams();
  const [params] = useSearchParams();
  const source = job ? null : params.get("source");
  const [items, setItems] = useState<Job[]>();
  const [tab, setTab] = useViewState("jobs.tab", "All");
  const [expanded, expand] = useViewState<string[]>("jobs.expanded", []);
  const [offset, move] = useViewState("jobs.offset", 0);
  const [partial, markPartial] = useState(false);
  const [next, setNext] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [reload, refresh] = useState(0);
  const [warning, warn] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: number;
    let legacy = false;
    type JobPage = {
      items: Job[];
      next_cursor?: number | null;
      by_video?: boolean;
    };
    async function read(): Promise<JobPage> {
      if (job) return { items: [await api<Job>("/jobs/" + job, { signal })] };
      // Older local servers limit rows before they reach the browser. Ask
      // for their full recent window when the first response may be cut off.
      const page = await api<JobPage>(
        `/jobs?by_video=true&limit=${legacy ? 100 : pageSize}&offset=${offset}` +
          (source ? "&video_id=" + encodeURIComponent(source) : ""),
        { signal },
      );
      if (
        !legacy &&
        page.by_video === undefined &&
        page.next_cursor == null &&
        page.items.length === pageSize
      ) {
        legacy = true;
        return read();
      }
      return page;
    }
    async function load() {
      try {
        const page = await read();
        if (!signal.aborted) {
          markPartial(page.by_video === undefined && page.items.length >= 100);
          setItems(
            source
              ? page.items.filter((j) => j.video_id === source)
              : page.items,
          );
          setNext(page.next_cursor ?? null);
          setError("");
        }
      } catch (e) {
        if (!signal.aborted) {
          setItems(undefined);
          setError(
            e instanceof RequestError && e.status === 404
              ? "This job is no longer available."
              : "Could not refresh job status. Reconnecting…",
          );
        }
      } finally {
        if (!signal.aborted && !document.hidden)
          timer = window.setTimeout(load, job ? 1800 : 4000);
      }
    }
    // The workspace keeps listening for access changes even in the background.
    // Restart this effect on return so an older in-flight read cannot win.
    function visibilityChanged() {
      clearTimeout(timer);
      if (!document.hidden) refresh((n) => n + 1);
    }
    document.addEventListener("visibilitychange", visibilityChanged);
    if (!document.hidden) void load();
    return () => {
      document.removeEventListener("visibilitychange", visibilityChanged);
      controller.abort();
      clearTimeout(timer);
    };
  }, [api, job, reload, offset, source, snapshot]);
  async function action(row: Job, name: string) {
    if (
      name === "cancel" &&
      !confirm(
        "Cancel " + (labels[row.stage] ?? row.stage) + " for this recording?",
      )
    )
      return;
    setBusy(true);
    warn("");
    try {
      await api(
        "/jobs/" + row.id + "/actions",
        post({ action: name, expected_revision: row.revision }),
      );
    } catch {
      warn("The job changed. Check its current status and try again.");
    } finally {
      setBusy(false);
      refresh((n) => n + 1);
    }
  }
  const buttons = (row: Job, scoped = false) =>
    controls[row.interrupted ? "paused" : row.state]?.map((name) => {
      const Icon = icons[name as keyof typeof icons];
      const label =
        name === "retry" ? "Resume" : name[0].toUpperCase() + name.slice(1);
      return (
        <button
          key={name}
          aria-label={
            scoped ? label + " " + (labels[row.stage] ?? row.stage) : undefined
          }
          disabled={busy}
          onClick={() => action(row, name)}
        >
          <Icon size={15} />
          {label}
        </button>
      );
    });
  function turnPage(position: number) {
    setItems(undefined);
    setNext(null);
    move(position);
  }
  const groups = groupRecordings(items ?? []);
  const filtered = (name: string) =>
    groups.filter((group) => inTab(group, name));
  const selected = job && items?.find((j) => j.id === job);
  return (
    <section className="queue">
      <div className="row job-title">
        {job && (
          <Link to={root + "/jobs"} aria-label="All jobs" title="All jobs">
            <ArrowLeft size={21} />
          </Link>
        )}
        <h1>{job ? "Recording progress" : "Jobs"}</h1>
        <button className="end" onClick={() => refresh((n) => n + 1)}>
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>
      {(!job || (selected && selected.video_id)) && (
        <CatalogShelf
          api={api}
          root={root}
          source={(selected && selected.video_id) || source || undefined}
          all={!job}
        />
      )}
      {(error || warning) && <p role="alert">{error || warning}</p>}
      {!items && !error && <p role="status">Loading jobs…</p>}
      {selected && (
        <Details item={selected} api={api} root={root}>
          {buttons(selected)}
        </Details>
      )}
      {!job && items && (
        <>
          <p className="queue-hint">
            Indexing by recording · Expand a recording to inspect or manage its
            stages.
          </p>
          {partial && (
            <p role="status">
              Showing the 100 most recent stages. Earlier stages may be missing
              until the local API restarts.
            </p>
          )}
          <div className="row job-filters">
            {Object.keys(filters).map((t) => (
              <button
                key={t}
                aria-pressed={t === tab}
                onClick={() => setTab(t)}
              >
                {t} <span>{filtered(t).length}</span>
              </button>
            ))}
          </div>
          <section className="panel job-list" aria-label="Work by recording">
            {filtered(tab).length === 0 && (
              <p className="card">No recordings in this view</p>
            )}
            {filtered(tab).map((group) => (
              <RecordingRow
                key={group.key}
                group={group}
                root={root}
                expanded={expanded.includes(group.key)}
                toggle={() =>
                  expand((keys) =>
                    keys.includes(group.key)
                      ? keys.filter((k) => k !== group.key)
                      : [...keys, group.key],
                  )
                }
                buttons={(row) => buttons(row, true)}
              />
            ))}
          </section>
          {(offset > 0 || next !== null) && (
            <nav aria-label="Recording pages" className="row queue-pages">
              <button
                disabled={!offset}
                onClick={() => turnPage(Math.max(0, offset - pageSize))}
              >
                Newer recordings
              </button>
              <small>Page {1 + offset / pageSize}</small>
              <button
                disabled={next === null}
                onClick={() => next !== null && turnPage(next)}
              >
                Older recordings
              </button>
            </nav>
          )}
        </>
      )}
    </section>
  );
}
