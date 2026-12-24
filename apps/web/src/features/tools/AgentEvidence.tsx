import {
  AudioLines,
  BookOpen,
  ChevronRight,
  ScanFace,
  Speech,
} from "lucide-react";
import type { components } from "../../api/generated";
import { Preview } from "../library/Preview";
import { Clip, ClipLink, timeSpan } from "../search/Clip";
import { groupFrames, matchAt } from "../search/clipBounds";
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
  sound:
    "No matching indexed sound was found. Play the recording to check the audio.",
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
const trackKinds = {
  face: ["Face", ScanFace],
  voice: ["Voice", Speech],
  sound: ["Sound", AudioLines],
} as const;

function MomentTracks({
  hit,
  api,
  root,
}: Pick<ToolProps, "api" | "root"> & { hit: Hit }) {
  if (!hit.tracks?.length) return null;
  return (
    <details className="moment-tracks" aria-label="Tracks at this moment">
      <summary>
        At this moment
        {hit.tracks.map((track, i) => {
          const [name, Icon] = trackKinds[track.kind];
          return (
            <span key={i}>
              <Icon aria-hidden="true" size={15} />
              {name} <bdi>{track.label}</bdi>
            </span>
          );
        })}
      </summary>
      <small>
        These tracks overlap the match. Timing alone doesn’t identify the
        speaker.
      </small>
      {hit.tracks.map((track, i) => (
        <ClipLink
          key={i}
          api={api}
          channel="tracks"
          hit={{
            video_id: hit.video_id,
            title: hit.title,
            start_ms: track.start_ms,
            end_ms: track.end_ms,
          }}
          to={moment(root, hit.video_id, track.start_ms)}
        >
          <span>
            {trackKinds[track.kind][0]} · <bdi>{track.label}</bdi>
          </span>
          <span>{timeSpan(track.start_ms, track.end_ms)}</span>
        </ClipLink>
      ))}
      {hit.more_tracks && (
        <small>Showing up to three tracks of each type.</small>
      )}
    </details>
  );
}
function describe(step: Step, strategy: string) {
  if (step.tool === "retrieve")
    return step.count === 1
      ? "1 candidate clip"
      : step.count + " candidate clips";
  if (step.tool === "correct")
    return step.result === "rewrite"
      ? "Retried with alternate wording"
      : "Retried with a focused term";
  if (step.tool === "context") return "Checked adjacent captions";
  if (step.tool === "verify" && strategy === "track" && step.count)
    return `Qwen3-VL checked ${step.count} ${step.count === 1 ? "clip" : "clips"}`;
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
  reviewFast,
}: Pick<ToolProps, "api" | "root"> & {
  result: Result;
  last: string;
  ask?: (hit: Hit, direction: "previous" | "next") => void;
  follow?: (id: string) => void;
  reviewFast?: () => void;
}) {
  const answer = result.answer;
  const visual = result.strategy === "visual";
  const unverifiedVisual = visual && !answer;
  // The server has already compared these frames. A declined candidate and
  // an unchecked one must keep their relative order in the original search.
  const hits = visual
    ? groupFrames(
        result.items,
        (h) => h.channel === "frame" && h.reference !== answer?.citation,
      )
    : ranked(result.items);
  const citation = answer && hits.find((h) => h.reference === answer.citation);
  const ordered = citation
    ? [citation, ...hits.filter((h) => h !== citation)]
    : hits;
  const checkedPair =
    result.strategy === "track" &&
    result.steps.some((s) => s.tool === "verify" && (s.count ?? 0) > 0);
  const unverifiedAction = checkedPair && result.state === "insufficient";
  const morePairs =
    checkedPair &&
    (result.limitations.includes("limited") ||
      result.steps.some(
        (s) => s.tool === "retrieve" && (s.count ?? 0) > hits.length,
      ));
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
            to={moment(root, citation.video_id, matchAt(citation))}
          >
            <BookOpen size={16} /> [{citation.reference}] {citation.title} ·{" "}
            {formatElapsed(matchAt(citation))} <ChevronRight size={15} />
          </ClipLink>
        </div>
      ) : unverifiedVisual && hits.length ? (
        <p role="status">
          The scene is unconfirmed. Review these clips in the original visual
          search order.
        </p>
      ) : unverifiedAction ? (
        <p role="status">
          Both face labels appeared together. The checked clips didn’t confirm
          the requested action.
        </p>
      ) : (
        <p role="status">
          {hits.length && hits.every((h) => h.channel === "sound")
            ? "These sound labels are estimates. Play the clips to check the audio."
            : result.strategy === "track" && hits.length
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
          <span key={i}>{describe(step, result.strategy)}</span>
        ))}
      </div>
      {result.limitations.map((key) => (
        <small key={key}>
          {key === "labels" && result.strategy === "track"
            ? "No shared observation matched both reviewed labels in this selection. No action check ran."
            : (limits[key] ?? "Coverage is incomplete.")}
        </small>
      ))}
      {(visual || unverifiedAction || morePairs) && reviewFast && (
        <div className="row">
          <button type="button" onClick={reviewFast}>
            {unverifiedAction || (unverifiedVisual && hits.length)
              ? "Review unverified clips in Fast"
              : "Review all candidates in Fast"}
          </button>
        </div>
      )}
      {hits.length > 0 && (
        <h3>
          {unverifiedVisual
            ? "Unverified clips"
            : checkedPair && citation && hits.length > 1
              ? "Verified clips"
              : citation
                ? "Cited clip"
                : "Candidate clips"}
        </h3>
      )}
      {ordered.map((h, i) => (
        <section key={h.reference} className="agent-hit">
          {i === 1 && citation && !checkedPair && (
            <h3>{visual ? "Unverified clips" : "Other candidates"}</h3>
          )}
          <ClipLink
            hit={h}
            api={api}
            channel={clipChannel(h)}
            to={moment(root, h.video_id, matchAt(h))}
            aria-label={"Review source " + h.reference}
          >
            <Preview api={api} video={h.video_id} at={matchAt(h)} />
            <div>
              <small>
                [{h.reference}] {channels[h.channel] ?? h.channel} ·{" "}
                <time>{formatElapsed(matchAt(h))}</time>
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
          <MomentTracks
            key={h.video_id + "/" + matchAt(h)}
            api={api}
            root={root}
            hit={h}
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
