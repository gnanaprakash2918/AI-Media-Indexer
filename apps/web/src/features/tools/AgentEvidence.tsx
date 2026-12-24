import { BookOpen, ChevronRight } from "lucide-react";
import type { components } from "../../api/generated";
import { Preview } from "../library/Preview";
import { Clip, ClipLink } from "../search/Clip";
import { formatElapsed } from "../review/clock";
import { moment, type ToolProps } from "./RecordingTool";
import { EvidenceScore, AnswerBasis } from "../search/EvidenceScore";
import { LayerControls } from "../search/PreviewTracks";
import { ranked } from "../search/resultOrder";
import { TrackIdentity } from "../search/TrackIdentity";
import "./ask.css";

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

export function AgentEvidence({
  api,
  root,
  result,
  last,
  ask,
  follow,
}: Pick<ToolProps, "api" | "root"> & {
  result: Result;
  last: string;
  ask?: (hit: Hit, direction: "previous" | "next") => void;
  follow?: (id: string) => void;
}) {
  const answer = result?.answer;
  const citation = result?.items.find((h) => h.reference === answer?.citation);
  const hits = ranked(result?.items ?? []);
  const ordered = citation
    ? [citation, ...hits.filter((h) => h !== citation)]
    : hits;
  return (
    <article
      className="panel card agent-response"
      aria-label="Answer and sources"
    >
      <h2 dir="auto">{last}</h2>
      {ask && hits.length > 0 && <LayerControls />}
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
            {ask && h.cue_id && (
              <>
                <button onClick={() => ask(h, "previous")}>
                  Previous line
                </button>
                <button onClick={() => ask(h, "next")}>Next line</button>
              </>
            )}
            {follow && (
              <button onClick={() => follow(h.video_id)}>
                Ask about this recording
              </button>
            )}
          </div>
        </section>
      ))}
    </article>
  );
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
