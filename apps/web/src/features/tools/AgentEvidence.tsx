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
  conflict:
    "Sources disagree on a number, date or time. Review the clips to check the details.",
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

function sceneGroups(result: Result) {
  // Handle responses from before the separate alternatives list as well.
  // Keep each confirmed event visible, even if another cut is close by.
  const confirmed: Hit[] = [];
  const pending: Hit[] = [];
  const failed: Hit[] = [];
  for (const h of [...result.items, ...(result.alternatives ?? [])]) {
    const reason = h.explanation.reason;
    if (
      result.answer &&
      (h.reference === result.answer.citation ||
        reason === "verified_motion" ||
        reason === "verified_image")
    ) {
      confirmed.push(h);
    } else if (reason === "declined") failed.push(h);
    else pending.push(h);
  }
  const unchecked = groupFrames(pending);
  const declined = groupFrames(failed);
  return {
    primary: confirmed.length
      ? confirmed
      : unchecked.length
        ? unchecked
        : declined,
    unchecked: confirmed.length ? unchecked : [],
    declined: confirmed.length || unchecked.length ? declined : [],
  };
}

export function AgentEvidence({
  api,
  root,
  result,
  last,
  ask,
  follow,
  reviewFast,
  hasScene,
}: Pick<ToolProps, "api" | "root"> & {
  result: Result;
  last: string;
  ask?: (hit: Hit, direction: "previous" | "next") => void;
  follow?: (id: string) => void;
  reviewFast?: () => void;
  hasScene?: boolean;
}) {
  const answer = result.answer;
  const visual = result.strategy === "visual";
  const textSearch = ["caption", "hybrid", "paired"].includes(result.strategy);
  const unverifiedVisual = visual && !answer;
  const review = visual && reviewFast ? sceneGroups(result) : null;
  const hits =
    review?.primary ??
    (visual
      ? groupFrames(
          result.items,
          (h) => h.channel === "frame" && h.reference !== answer?.citation,
        )
      : ranked(result.items));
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
      ) : hasScene ? (
        <p role="status">
          The action is shown above. The face checks could not confirm who took
          part.
        </p>
      ) : unverifiedVisual && hits.length ? (
        <p role="status">
          {review && hits.every((h) => h.explanation.reason === "declined")
            ? "No clip passed the check. You can still play the clips below."
            : "These clips are suggestions. The requested scene is unconfirmed."}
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
      {(visual || textSearch || unverifiedAction || morePairs) &&
        reviewFast && (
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
            : (checkedPair || review) && citation && hits.length > 1
              ? "Verified clips"
              : citation
                ? "Cited clip"
                : "Candidate clips"}
        </h3>
      )}
      {ordered.map(renderClip)}
      {textSearch && !!result.alternatives?.length && (
        <details className="weaker-results">
          <summary>
            Other candidate clips ({result.alternatives.length})
          </summary>
          <p>These clips matched the search but were not cited in an answer.</p>
          {ranked(result.alternatives).map((hit) => renderClip(hit, 0))}
        </details>
      )}
      {!!review?.unchecked.length && (
        <details className="weaker-results">
          <summary>
            {review.unchecked.length} unchecked{" "}
            {review.unchecked.length === 1 ? "clip" : "clips"}
          </summary>
          <p>These clips looked similar and still need review.</p>
          {review.unchecked.map(renderClip)}
        </details>
      )}
      {!!review?.declined.length && (
        <details className="weaker-results">
          <summary>
            {review.declined.length}{" "}
            {review.declined.length === 1 ? "clip" : "clips"} failed the check
          </summary>
          <p>The model could not confirm the requested scene in these clips.</p>
          {review.declined.map(renderClip)}
        </details>
      )}
    </article>
  );

  function renderClip(h: Hit, i: number) {
    return (
      <section key={h.reference} className="agent-hit">
        {i === 1 && citation && !checkedPair && !review && (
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
            ) : !review || h !== citation || h.excerpt !== answer?.text ? (
              <p dir="auto">{h.excerpt ?? h.label}</p>
            ) : null}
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
              <button onClick={() => ask(h, "previous")}>Previous line</button>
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
    );
  }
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
