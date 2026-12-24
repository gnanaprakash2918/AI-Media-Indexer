import { Link } from "react-router-dom";
import { ArrowUpRight } from "lucide-react";
import type { Job } from "./Queue";
import { labels } from "./Recovery";

export const outputUnits: Record<string, string> = {
  voice: "turns",
  scene: "scenes",
  face: "appearances",
  ocr: "text intervals",
  sound: "sound events",
  object: "object tracks",
};

export function duration(ms: number) {
  if (!Number.isFinite(ms) || ms < 0) return "—";
  if (ms < 1000) return ms + "ms";
  const h = Math.floor(ms / 3600000);
  const m = Math.floor(ms / 60000) % 60;
  return (h ? h + "h " : "") + (m ? m + "m " : "") + (ms % 60000) / 1000 + "s";
}

function wait(job: Job) {
  return (
    job.timing?.queue_ms ??
    (job.attempts === 1 && job.started_at
      ? Date.parse(job.started_at) - Date.parse(job.created_at)
      : null)
  );
}

function phaseNames(job: Job): Record<string, string> {
  const rebuild = ["frames", "embeddings", "reindex"].includes(job.stage);
  return {
    setup: "Worker setup",
    "job.preparing": rebuild ? "Check saved media" : "Prepare playback",
    "job.analyzing":
      job.stage === "subtitle"
        ? "Read subtitles"
        : job.stage === "reindex"
          ? labels.transcribe
          : (labels[job.stage] ?? "Analysis"),
    "job.saving": "Save playback",
    "job.embedding": "Transcript embeddings",
    "job.frames": "Frame indexing",
    "job.clips": "Clip indexing",
    "job.timeline": "Build timeline",
    "job.clustering":
      job.stage === "face" ? "Group appearances" : "Group voices",
    "job.publishing": "Publish to library",
  };
}

export function JobSummary({ job, root }: { job: Job; root: string }) {
  const tasks = job.analyses ?? [];
  const complete = tasks.every((t) => t.state === "committed");
  const queued = Date.parse(job.created_at);
  const start = Date.parse(job.started_at ?? "") - queued;
  const end = Date.parse(job.finished_at ?? "") - queued;
  // Only the selected run's own children count. Concurrent workers share a clock.
  const total = complete
    ? Math.max(
        end,
        ...tasks.map((t) => Date.parse(t.finished_at ?? "") - queued),
      )
    : end;
  const queue = wait(job);
  const previous = job.timing?.previous_ms;
  const steps = job.timing?.steps ?? [];
  const names = phaseNames(job);
  function interval(label: string, offset: number, ms: number, note?: string) {
    const measured =
      total > 0 && offset >= 0 && ms >= 0 && offset + ms <= total;
    return (
      <div className="job-interval">
        <span>
          {label}
          {note && <small>{note}</small>}
        </span>
        <span className="job-scale" aria-hidden="true">
          {measured && ms > 0 && (
            <i
              style={{
                left: (100 * offset) / total + "%",
                width: (100 * ms) / total + "%",
              }}
            />
          )}
        </span>
        <b>{duration(ms)}</b>
      </div>
    );
  }
  let offset = start;
  return (
    <div className="job-timing">
      <div className="timing-total">
        <b>{complete ? "Total elapsed" : "Core elapsed"}</b>
        <strong>{duration(total)}</strong>
      </div>
      <small>
        {complete && tasks.length
          ? "From queue to last result. Parallel analyses count once."
          : "From queue to the end of processing."}
      </small>
      <div className="timing-queue">
        {queue != null && interval("Queue wait", 0, queue)}
        {previous != null &&
          previous > 0 &&
          interval("Earlier attempts and waits", queue ?? 0, previous)}
      </div>
      <h3 className="row">
        {job.attempts > 1
          ? "Final attempt"
          : tasks.length
            ? "Core processing"
            : "Processing"}
        <span className="end">{duration(end - start)}</span>
      </h3>
      {steps.length ? (
        steps.map(({ step, duration_ms }, i) => {
          const row = interval(names[step] ?? step, offset, duration_ms);
          offset += duration_ms;
          return <div key={i}>{row}</div>;
        })
      ) : (
        <small>Step timings were not recorded for this job.</small>
      )}
      {complete && tasks.length > 0 && (
        <div className="timing-analyses">
          <h3>Multimodal indexing</h3>
          <p role="status">
            {tasks.length} of {tasks.length} analyses complete · All selected
            streams processed
          </p>
          {[...tasks]
            .sort(
              (a, b) =>
                Date.parse(a.started_at ?? "") - Date.parse(b.started_at ?? ""),
            )
            .map((task) => {
              const at = Date.parse(task.started_at ?? "");
              const delay = wait(task);
              const note = [
                task.cue_count != null &&
                  task.cue_count.toLocaleString() +
                    " " +
                    (outputUnits[task.stage] ?? "results"),
                delay != null && duration(delay) + " queued",
                task.attempts > 1 && "Attempt " + task.attempts,
              ]
                .filter(Boolean)
                .join(" · ");
              return (
                <Link to={root + "/jobs/" + task.id} key={task.id}>
                  {interval(
                    labels[task.stage] ?? task.stage,
                    at - queued,
                    Date.parse(task.finished_at ?? "") - at,
                    note,
                  )}
                  <ArrowUpRight size={14} />
                </Link>
              );
            })}
        </div>
      )}
    </div>
  );
}
