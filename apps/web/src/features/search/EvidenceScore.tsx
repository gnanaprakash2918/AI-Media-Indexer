import type { ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { Link } from "react-router-dom";
import type { components } from "../../api/generated";
import { formatElapsed } from "../review/clock";
import "./evidence.css";

export type Explanation = components["schemas"]["Explanation"];

const reasons: Record<string, string> = {
  compound:
    "The selected voice turn, caption terms and face track overlap this frame. Visual similarity ranks the clips. Check the details and who spoke in playback.",
  compound_motion:
    "The local model checked the action across three frames in order with the selected face outlined. Review the outcome and who spoke in the clip.",
  compound_visual:
    "The visual verifier also supported the requested details on a frame with the selected face marked. This does not verify speaker identity.",
  exact:
    "The current caption contains the exact phrase. This checks the text only.",
  neighbor:
    "This is the nearest non-overlapping caption on the requested side of the source line.",
  terms:
    "The caption matched the search terms. Check the wording and context in the clip.",
  paired:
    "The sampled frame falls inside a caption containing the exact phrase. The scene still needs visual confirmation.",
  aligned:
    "A similar frame fell inside a semantically related caption. The timing alone cannot establish a connection.",
  event:
    "The query matches a recorded label. Check the detected event or reviewed name in this clip.",
  event_alignment:
    "Matching labels and other signals share a time in this recording. Check the detected events in playback.",
  face_pair:
    "Both reviewed face labels have a detection on the same frame. Labels are local to the recording and can be corrected during review.",
  face_scene:
    "Scene similarity ranks these clips after the required face labels match. A similar image alone cannot confirm an action or who performed it.",
  screen:
    "Recognized screen text matched the query. Check the lettering in the image.",
  overlap:
    "This track overlaps a search hit. Overlap alone cannot identify a speaker or a person.",
  track_id:
    "This clip belongs to the exact track ID in this recording. Renaming the track does not change its ID.",
  group_id: "The track belongs to the selected group in this recording.",
  number:
    "This track has the requested original number. Numbers can repeat across recordings.",
  track:
    "This indexed interval passed the track filters. Labels apply within this recording and cannot prove identity.",
  similar:
    "The model ranked this sample by similarity to the query. Review it to confirm the match.",
  weak: "This was among the closest samples, but the similarity score was zero or negative.",
  retry:
    "Only the revised search found this candidate. Check it against the original question.",
  order:
    "Both indexed events occur in the requested order within the allowed gap in one recording.",
  visual_order:
    "The events occur in order within the allowed gap. The visual step uses similarity and needs review.",
  verified_image:
    "The local model checked the proposed answer against the actual sampled frame and the original request.",
  verified_motion:
    "The local model checked the requested action against three frames from the recording in time order.",
  verified_pair:
    "The local model checked the original scene and its proposed description against the two marked subjects. The names come from reviewed labels.",
  verified_text:
    "The answer quotes this source verbatim. A second model check found that it answers the question.",
  declined:
    "The evidence check did not support this candidate for the question. It remains available for review.",
};
const names: Record<string, string> = {
  fusion: "Initial ranking",
  multimodal: "Qwen3-VL adjustment",
  appearance: "Appearance similarity",
  action: "Action similarity",
  place: "Location similarity",
  frame: "SigLIP 2",
  sound: "Zipformer sound",
  object: "YOLOX object",
  transcript: "BGE-M3",
  keyword: "Caption terms",
  bm25: "BM25 caption terms",
  ocr: "PP-OCRv4",
  filter: "Indexed event",
  combined: "Combined results",
  terms: "Text matches",
  frames: "Visual results",
  original: "Original search",
  retry: "Retry",
  mask: "Mask track",
  face: "Face track",
  voice: "Voice turn",
  scene: "Scene",
};

function score(info: Explanation) {
  switch (info.metric) {
    case "fusion":
      return "Rank score " + info.score.toFixed(5);
    case "filter":
      return "Filter score " + info.score + " / 1";
    case "sequence":
      return "Pair score " + info.score.toFixed(3) + " / 2";
    case "similarity":
      return "Similarity " + info.score.toFixed(4);
  }
}

const levels = [
  "Unsupported",
  "Suggested",
  "Condition matched",
  "Source checked",
];

function EvidenceLevel({ info }: { info: Explanation }) {
  const value = info.confidence;
  return (
    <>
      <span className="evidence-level" data-level={value}>
        <span aria-hidden="true">
          {[1, 2, 3].map((n) => (
            <i key={n} data-active={n <= value} />
          ))}
        </span>
        {info.reason === "face_scene" ? "Scene suggested" : levels[value]}
      </span>
      {info.rerank?.vision != null && info.rerank.joint == null ? (
        <span className="match-score">
          Visual score {info.rerank.vision.toFixed(3)}
        </span>
      ) : (
        info.match_score != null && (
          <span className="match-score">
            Match {Math.round(info.match_score * 100)}/100
          </span>
        )
      )}
    </>
  );
}

export function AnswerBasis({ info }: { info?: Explanation }) {
  if (!info) return null;
  return (
    <div className="answer-basis">
      <EvidenceLevel info={info} />
      <span>{reasons[info.reason]}</span>
    </div>
  );
}

export function EvidenceScore({
  info,
  label = "Why this clip",
  link,
  children,
}: {
  info?: Explanation;
  label?: string;
  link?: (at: number) => string;
  children?: ReactNode;
}) {
  if (!info)
    return children ? (
      <details>
        <summary>{label}</summary>
        {children}
      </details>
    ) : null;
  return (
    <details className="evidence-score">
      <summary>
        <EvidenceLevel info={info} />
        <span className="evidence-toggle">
          {label}
          <ChevronDown size={14} aria-hidden="true" />
        </span>
      </summary>
      <div className="evidence-details">
        <span>
          {reasons[info.reason]}
          {info.reason === "event_alignment" &&
            info.signals.some(
              (s) => s.channel === "voice" || s.channel === "face",
            ) &&
            " Overlap cannot establish who spoke."}
        </span>
        <strong>
          {info.rerank
            ? "Rerank score " + info.rerank.score.toFixed(3)
            : score(info)}
        </strong>
        <small>
          Match strength reflects the available evidence for this query.
          Verification is shown separately. Scores do not estimate the
          probability that the whole request is correct.
        </small>
        {info.rerank && (
          <>
            <strong>Second pass · candidate #{info.rerank.prior}</strong>
            {info.rerank.vision != null && info.rerank.joint == null ? (
              <small>
                Qwen3-VL · Visual relevance {info.rerank.vision.toFixed(3)}
              </small>
            ) : (
              <small>
                {info.rerank.method === "facets"
                  ? "Balanced visual details · weakest requested detail ranked #" +
                    info.rerank.weakest_rank
                  : info.rerank.method === "minilm"
                    ? "Local MiniLM · text relevance " +
                      info.rerank.logit?.toFixed(2) +
                      " (raw)"
                    : "Indexed signals only"}
                {info.rerank.coverage != null &&
                  (info.metric === "filter" ||
                    info.signals.some((s) =>
                      ["transcript", "keyword", "bm25"].includes(s.channel),
                    )) &&
                  " · " +
                    Math.round(info.rerank.coverage * 100) +
                    "% of caption query words matched"}
              </small>
            )}
            {info.rerank.vision != null && info.rerank.joint != null && (
              <small>
                Qwen3-VL · Frame {info.rerank.vision.toFixed(3)}
                {" · With context " + info.rerank.joint.toFixed(3)}
              </small>
            )}
            {(info.rerank.vision == null || info.rerank.joint != null) &&
              info.rerank.contributions &&
              Object.entries(info.rerank.contributions)
                .sort(([, a], [, b]) => b - a)
                .map(([kind, value]) => (
                  <span className="evidence-line" key={kind}>
                    <span>
                      {kind === "transcript"
                        ? "Caption relevance"
                        : (names[kind] ?? kind)}
                    </span>
                    <span>+{value.toFixed(5)}</span>
                  </span>
                ))}
            <small>{score(info)} before reranking.</small>
          </>
        )}
        {children}
        {info.signals.map((s, index) => {
          const reviewedLabel =
            info.metric === "fusion" &&
            (s.channel === "face" || s.channel === "voice") &&
            s.value === 1;
          const line = (
            <>
              <time>{formatElapsed(s.at)}</time>
              <span>
                {s.retry && "Retry · "}
                {names[s.channel] ?? s.channel} ·{" "}
                {reviewedLabel ? "Label matched" : s.value.toFixed(4)}
                {!reviewedLabel && s.rank && " · #" + s.rank}
              </span>
            </>
          );
          return link ? (
            <Link key={index} className="evidence-line" to={link(s.at)}>
              {line}
            </Link>
          ) : (
            <span className="evidence-line" key={index}>
              {line}
            </span>
          );
        })}
        {info.metric === "fusion" && (
          <>
            <strong>Initial rank contributions</strong>
            {info.votes.map((v) => (
              <span className="evidence-line" key={v.source}>
                <span>
                  {names[v.source] ?? v.source} #{v.rank}
                  {v.weight != null && " · weight " + v.weight}
                </span>
                <span>+{((v.weight ?? 1) / (60 + v.rank)).toFixed(6)}</span>
              </span>
            ))}
            <small>
              Each vote adds weight ÷ (60 + position). The default weight is 1.
              A caption found by both terms and similarity votes once.
            </small>
          </>
        )}
        {info.metric === "sequence" && (
          <small>
            The pair score adds the two event scores. An indexed filter match
            contributes one point.
          </small>
        )}
        {info.metric === "filter" && (
          <small>
            One point means the filter passed. Any detector score is shown
            separately.
          </small>
        )}
        {info.metric === "similarity" && (
          <small>
            Cosine similarity ranges from −1 to 1. Higher values mean a closer
            embedding match.
          </small>
        )}
      </div>
    </details>
  );
}
