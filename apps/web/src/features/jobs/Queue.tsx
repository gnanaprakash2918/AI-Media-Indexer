import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  Activity,
  ArrowLeft,
  ArrowUpRight,
  AudioLines,
  Check,
  ChevronRight,
  CircleAlert,
  Clock3,
  FileText,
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
import "./jobs.css";

interface Job {
  analyses?: { id: string; stage: string; state: string }[];
  id: string;
  revision: number;
  state: string;
  stage: string;
  attempts: number;
  title?: string;
  video_id?: string;
  size?: number;
  duration_ms?: number;
  step?: string;
  cue_count?: number;
  frame_count?: number;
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
const labels: Record<string, string> = {
  mask: "SAM 2.1 object tracking",
  scene: "Scene segmentation",
  sound: "Sound recognition",
  object: "Object detection",
  ocr: "On-screen text recognition",
  face: "Face tracking",
  voice: "Speaker diarization",
  transcribe: "Whisper transcription",
  reindex: "Refresh transcript and frames",
  frames: "Frame indexing",
  embeddings: "Rebuild search index",
  subtitle: "Subtitle indexing",
  playback: "Video processing",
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
    if (job.state === "running" && job.step === "job.frames")
      return "Indexing video frames with SigLIP 2";
    if (job.state === "committed" && job.frame_count) {
      const title =
        job.stage === "frames" || !job.cue_count
          ? "Video index"
          : "Video and transcript index";
      return title + " · " + job.frame_count.toLocaleString() + " frames";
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
  return formatElapsed(ms).slice(0, -4);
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
  const vision =
    !tracking &&
    (!!j.frame_count || j.step === "job.frames" || j.stage === "frames");
  const stage = complete
    ? vision
      ? 5
      : 4
    : j.step === "job.publishing"
      ? vision
        ? 4
        : 3
      : j.step === "job.frames"
        ? 3
        : j.step === "job.analyzing" || j.step === "job.embedding"
          ? 2
          : 1;
  const steps = [
    ["Upload verified", "Recording and permissions checked"],
    ["Prepare playback", "Check streams and preserve audio"],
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
            j.frame_count
              ? j.frame_count + " frames indexed"
              : "Encoding periodic samples and scene changes",
          ],
        ]
      : []),
    ["Publish to library", "Make the recording available for review"],
  ];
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
        <section className="panel card">
          <h2 className="row">
            <Activity size={19} className="accent" /> Indexing progress
          </h2>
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
          {!!j.analyses?.length && (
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
              {j.analyses.map((child) => (
                <Link
                  className="row"
                  key={child.id}
                  to={root + "/jobs/" + child.id}
                >
                  {labels[child.stage] ?? child.stage}
                  <small className="end">
                    {child.state === "committed"
                      ? "Complete"
                      : child.state.replace("_", " ")}{" "}
                    →
                  </small>
                </Link>
              ))}
            </div>
          )}
        </section>
        <aside className="panel card">
          <h2 className="row">
            <Clock3 size={18} className="accent" /> Run details
          </h2>
          <dl>
            {[
              ["Queued", when(j.created_at)],
              ["Started", j.started_at ? when(j.started_at) : "Waiting"],
              [
                complete ? "Completed" : "Stopped",
                j.finished_at ? when(j.finished_at) : "—",
              ],
              ["Processing time", elapsed(j)],
              ["Attempts", String(j.attempts)],
              [
                tracking ? "Track intervals" : "Transcript cues",
                String(j.cue_count ?? "—"),
              ],
              ["Indexed frames", String(j.frame_count ?? "—")],
              ["Job ID", j.id.slice(0, 8)],
            ].map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </aside>
      </div>
    </>
  );
}
export function Queue({ api, root }: { api: Client; root: string }) {
  const { job } = useParams();
  const [items, setItems] = useState<Job[]>();
  const [tab, setTab] = useState("All");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [reload, refresh] = useState(0);
  const [warning, warn] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: number;
    async function load() {
      try {
        const rows = job
          ? [await api<Job>("/jobs/" + job, { signal })]
          : (await api<{ items: Job[] }>("/jobs", { signal })).items;
        if (!signal.aborted) {
          setItems(rows);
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
        if (!signal.aborted) timer = window.setTimeout(load, job ? 1800 : 4000);
      }
    }
    load();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [api, job, reload]);
  async function action(row: Job, name: string) {
    if (name === "cancel" && !confirm("Cancel indexing for this recording?"))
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
  const buttons = (row: Job) =>
    controls[row.state]?.map((name) => {
      const Icon = icons[name as keyof typeof icons];
      return (
        <button key={name} disabled={busy} onClick={() => action(row, name)}>
          <Icon size={15} />
          {name[0].toUpperCase() + name.slice(1)}
        </button>
      );
    });
  const filtered = (name: string) =>
    items?.filter(
      (row) => name === "All" || filters[name].includes(row.state),
    ) ?? [];
  const selected = job && items?.find((j) => j.id === job);
  return (
    <section className="queue">
      <div className="row job-title">
        {job && (
          <Link to={root + "/jobs"} aria-label="All jobs" title="All jobs">
            <ArrowLeft size={21} />
          </Link>
        )}
        <h1>{job ? "Job details" : "Jobs"}</h1>
        <button className="end" onClick={() => refresh((n) => n + 1)}>
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>
      {(error || warning) && <p role="alert">{error || warning}</p>}
      {!items && !error && <p role="status">Loading jobs…</p>}
      {selected && (
        <Details item={selected} api={api} root={root}>
          {buttons(selected)}
        </Details>
      )}
      {!job && items && (
        <>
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
          <section className="panel job-list">
            {filtered(tab).length === 0 && (
              <p className="card">No jobs in this view</p>
            )}
            {filtered(tab).map((row) => {
              const Icon =
                row.frame_count || row.step === "job.frames"
                  ? Film
                  : row.stage === "transcribe"
                    ? AudioLines
                    : row.stage === "subtitle"
                      ? FileText
                      : Film;
              return (
                <article key={row.id}>
                  <Link to={root + "/jobs/" + row.id}>
                    <span className="kind">
                      <Icon size={19} />
                    </span>
                    <div>
                      <b>{row.title ?? row.stage}</b>
                      <small>
                        {jobLabel(row)} · {when(row.created_at)}
                      </small>
                    </div>
                    <Badge state={row.state} />
                    <ChevronRight size={17} />
                  </Link>
                  {buttons(row)}
                </article>
              );
            })}
          </section>
        </>
      )}
    </section>
  );
}
