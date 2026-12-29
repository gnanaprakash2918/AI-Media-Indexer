import "../library/frame-strip.css";
import { ObjectLookup } from "../search/ObjectLookup";
import { Clip, ClipLink, timeSpan } from "./Clip";
import { groupFrames, matchAt, matchEnd, type Timing } from "./clipBounds";
import { EvidenceScore, type Explanation } from "./EvidenceScore";
import { ranked, section } from "./resultOrder";
import { Link } from "react-router-dom";
import type { VisualResult } from "./FrameSearch";
import { ScanSearch } from "lucide-react";
type NamedPerson = {
  label: string;
  pair?: [string, string];
  channels: ("face" | "voice")[];
  required: ("face" | "voice")[];
  visual: string;
  topic: string;
};
export type Results = {
  items: Scene[];
  missing: string[];
  preferred_channels?: string[];
  comparison?: "qwen" | "unavailable";
  comparison_input?: "video" | "frame";
  person?: NamedPerson | null;
  query_shortened?: boolean;
  constrained?: boolean;
  joint?: {
    voice: string;
    topic: string;
    face: string;
    scene: string;
    facets: Record<string, string>;
    frames: number;
  };
  has_more?: boolean;
  more_screen_text?: boolean;
  limited_channels?: string[];
  visual?: VisualResult | null;
};
import { type Client } from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";
type Match = { at: number; score: number; rank?: number };
const eventNames = {
  object: "Detected object",
  sound: "Sound",
  mask: "Mask",
  face: "Face label",
  voice: "Voice label",
};
const eventTypes = Object.keys(eventNames) as (keyof typeof eventNames)[];
interface Scene extends Timing {
  explanation?: Explanation;
  video_id: string;
  title: string;
  matches: Partial<
    Record<keyof typeof eventNames, Match & { text: string }>
  > & {
    frame?: Match;
    transcript?: Match;
    keyword?: Match;
    bm25?: Match;
    ocr?: Match & { text: string };
  };
  id?: string;
  cue_id?: string | null;
  rank_score: number;
  alignment?: "overlap" | "single";
  excerpt?: string;
}

function describePersonResults(
  person: NamedPerson,
  empty: boolean,
  missingVisual: boolean,
) {
  if (person.pair) {
    if (!person.channels.length)
      return "No indexed frame has both reviewed face labels in this selection. Check the exact names saved for this recording.";
    if (empty)
      return "Both faces were observed together, but no indexed image at that time supported the requested scene.";
    return person.visual
      ? "Both face labels were observed in the same frame. Play each clip to check the action."
      : "Both face labels were observed in the same frame.";
  }
  const both = person.required.length === 2;
  if (empty) {
    if (person.visual && missingVisual)
      return "Visual search was unavailable for some or all of the selection. Check frame indexing before trying again.";
    if (both && (person.visual || person.topic))
      return "No indexed moment met all the requested conditions at the same time. Try searching for the appearance or speech separately.";
    if (person.visual && person.required.includes("face"))
      return person.channels.includes("face")
        ? "No indexed frame matched the scene and the reviewed face together. Brief actions can fall between sampled frames."
        : "No reviewed face label matched this name in the selection. Check the saved name or choose another recording.";
    return both
      ? "No matching face and voice overlap was found in this selection."
      : "No indexed moment matched all requested details.";
  }
  if (both) return "Only intervals where the two labels overlap are shown.";
  const roles = person.required.length ? person.required : person.channels;
  if (roles.length === 2)
    return "Showing clips with either label and where they overlap.";
  return roles[0] === "voice"
    ? "Showing voice turns with this label."
    : "Showing appearances with this label.";
}

function PersonSummary({
  person,
  empty,
  missingVisual,
  root,
}: {
  person: NamedPerson;
  empty: boolean;
  missingVisual: boolean;
  root: string;
}) {
  const channels = person.channels.filter(
    (kind) => !person.required.length || person.required.includes(kind),
  );
  return (
    <section className="paired-summary" aria-label="Reviewed labels">
      <h2>
        {empty ? "Looking for" : "Moments with"} <bdi>{person.label}</bdi>
      </h2>
      <div className="row signal-labels">
        {person.pair ? (
          <span className="alignment">Both faces required</span>
        ) : (
          channels.map((kind) => (
            <span className="alignment" key={kind}>
              {kind === "voice" ? "Voice label" : "Face label"}
            </span>
          ))
        )}
        {person.topic && (
          <span className="alignment">
            Requested topic · <bdi>{person.topic}</bdi>
          </span>
        )}
        {person.visual && (
          <span className="alignment">
            Scene · <bdi>{person.visual}</bdi>
          </span>
        )}
      </div>
      <p role="status">{describePersonResults(person, empty, missingVisual)}</p>
      {empty &&
        (person.pair ||
          (person.required.includes("face") && !channels.includes("face"))) && (
          <Link className="accent" to={root + "/people"}>
            Review face labels
          </Link>
        )}
      {channels.length === 2 && (
        <small>
          Matching labels and timing alone cannot confirm who spoke.
        </small>
      )}
    </section>
  );
}

export function relatedSections({
  api,
  root,
  result,
  language,
  individualFrames = false,
}: {
  api: Client;
  root: string;
  result: Results;
  language: string;
  individualFrames?: boolean;
}) {
  const frames = result.visual;
  const mixed = result.items.filter(
    ({ matches: m }) =>
      m.ocr ||
      m.transcript ||
      m.bm25 ||
      (m.keyword && m.frame) ||
      eventTypes.some((kind) => m[kind]),
  );
  const priority = [
    ["frame", "visuals"],
    ["transcript", "speech"],
    ["sound", "sound"],
    ["ocr", "on-screen text"],
  ]
    .filter(([channel]) => result.preferred_channels?.includes(channel))
    .map(([, label]) => label);
  const reranked =
    (mixed.length > 0 || priority.length > 0 || !!result.comparison) &&
    result.items.some((s) => s.explanation?.rerank);
  const candidates = reranked ? result.items : mixed;
  const ordered = ranked(candidates);
  const scenes = individualFrames
    ? ordered
    : groupFrames(
        ordered,
        (s) => !!s.matches.frame && Object.keys(s.matches).length === 1,
      );
  // A long caption may cover several independent visual events. Only its
  // measured anchor duplicates a frame result from the current API.
  const presented = new Set<string>();
  for (const item of candidates) {
    if (item.matches.frame)
      presented.add(item.video_id + "/" + item.matches.frame.at);
  }
  const separate = ranked(frames?.items ?? []).filter(
    (hit) =>
      !presented.has(hit.video_id + "/" + hit.start_ms) &&
      (individualFrames ||
        hit.visual_group != null ||
        !candidates.some(
          (s) =>
            s.video_id === hit.video_id &&
            s.matches.frame &&
            hit.start_ms >= s.start_ms &&
            hit.start_ms < matchEnd(s),
        )),
  );
  const visual = individualFrames ? separate : groupFrames(separate);
  const hasEvents = scenes.some((s) => eventTypes.some((k) => s.matches[k]));
  const visualPanel =
    frames &&
    !result.constrained &&
    (visual.length || !frames.items.length || frames.unindexed_video_count)
      ? section("visual", visual, (rows, first) => (
          <section className="visual-results" aria-label="Visual matches">
            <div className="row">
              <ScanSearch size={20} />
              <h2>Visual matches</h2>
              <small className="end">SigLIP 2</small>
            </div>
            {frames.frame_count ? (
              <>
                {first && (
                  <p role="status">
                    {frames.frame_count.toLocaleString()} frames searched across{" "}
                    {frames.video_count}{" "}
                    {frames.video_count === 1 ? "recording" : "recordings"}
                    {language
                      ? " · Language filters apply to transcripts only"
                      : ""}
                  </p>
                )}
                <div className="frame-strip">
                  {rows.map((hit) => (
                    <article key={hit.video_id + "/" + hit.start_ms}>
                      <ClipLink
                        hit={hit}
                        api={api}
                        channel="visual"
                        className="frame-match"
                        to={
                          root +
                          "/video/" +
                          hit.video_id +
                          "/review?at=" +
                          hit.start_ms
                        }
                      >
                        <Preview
                          api={api}
                          video={hit.video_id}
                          at={hit.start_ms}
                        />
                        <time>{formatElapsed(hit.start_ms)}</time>
                        <b dir="auto">{hit.title}</b>
                        {!hit.explanation && (
                          <small>
                            Visual similarity {hit.score.toFixed(3)}
                          </small>
                        )}
                      </ClipLink>
                      <EvidenceScore info={hit.explanation} />
                      <Clip api={api} hit={hit} channel="visual" />
                      <ObjectLookup />
                    </article>
                  ))}
                </div>
              </>
            ) : (
              <p role="status">No searchable video frames in this selection.</p>
            )}
            {first && !!frames.unindexed_video_count && (
              <p>
                {frames.unindexed_video_count}{" "}
                {frames.unindexed_video_count === 1
                  ? "video has"
                  : "videos have"}{" "}
                no current frame index.{" "}
                <Link className="accent" to={root + "/player"}>
                  Open a video to index its frames
                </Link>
              </p>
            )}
          </section>
        ))
      : null;
  const combined = section("combined", scenes, (rows, first) => (
    <>
      {first && (
        <>
          {result.comparison === "unavailable" && (
            <p role="status">
              The extra frame comparison was unavailable. Showing the initial
              ranking.
            </p>
          )}
          {result.more_screen_text && !result.limited_channels?.length && (
            <p>
              Screen text ranking uses the first 100 matching intervals. Narrow
              the search to a recording to see more.
            </p>
          )}
          {result.query_shortened && (
            <p>
              Similarity search used the first 160 characters. Transcript lookup
              used the full query.
            </p>
          )}
          {!!result.limited_channels?.length && (
            <p role="status">
              Showing a limited selection of{" "}
              {result.limited_channels.join(", ")} matches. Narrow the recording
              or search the channel directly.
            </p>
          )}
          {result.missing.length > 0 && (
            <p>Unavailable channels · {result.missing.join(", ")}</p>
          )}
          {result.person && (
            <PersonSummary
              person={result.person}
              empty={scenes.length === 0}
              missingVisual={result.missing.includes("visual")}
              root={root}
            />
          )}
          {result.joint && (
            <section className="paired-summary" aria-label="Shared moment">
              <div className="row signal-labels">
                <span className="alignment">Voice · {result.joint.voice}</span>
                <span className="alignment">Topic · {result.joint.topic}</span>
                <span className="alignment">Face · {result.joint.face}</span>
              </div>
              <p>Visual details · {result.joint.scene}</p>
              <p role="status">
                {scenes.length
                  ? `${scenes.length} candidate ${scenes.length === 1 ? "clip" : "clips"} · ${result.joint.frames} aligned ${result.joint.frames === 1 ? "frame" : "frames"}`
                  : result.joint.frames
                    ? "The tracks and topic overlap, but the sampled images did not support every visual clause."
                    : "No joint match. Check the face and voice labels, caption wording and frame index."}
              </p>
              <small>
                Only overlapping evidence from one recording qualifies. Play the
                clip to check the speaker, clothing, action and location.{" "}
                <Link className="accent" to={root + "/people"}>
                  Review faces &amp; voices
                </Link>
              </small>
            </section>
          )}
          {result.constrained && !result.joint && (
            <div role="status" className="paired-summary">
              {scenes.length
                ? `${scenes.length} ranked clips · ${frames?.frame_count?.toLocaleString() ?? 0} indexed frames searched`
                : "No indexed frame overlapped a matching caption."}
              {result.has_more && " Showing the highest ranked clips."}
              {!!frames?.unindexed_video_count && (
                <p>
                  {frames.unindexed_video_count} recordings lack a current frame
                  index.
                </p>
              )}
            </div>
          )}
        </>
      )}
      {rows.length > 0 && (
        <>
          {!result.person && (
            <h2>
              {result.joint
                ? "Shared moments"
                : result.constrained
                  ? "Scene + speech"
                  : hasEvents || priority.length > 0
                    ? "Combined matches"
                    : "Related scenes"}
            </h2>
          )}
          <small>
            {result.comparison === "qwen" &&
              (result.comparison_input === "video"
                ? "Qwen3-VL compared ordered frames around each leading match. "
                : result.comparison_input === "frame"
                  ? "Qwen3-VL compared one frame per leading match. "
                  : "Qwen3-VL compared leading frames with and without the available context. ")}
            {priority.length > 0 &&
              "Your query gives more weight to " +
                new Intl.ListFormat("en").format(priority) +
                ". "}
            {reranked
              ? "Open “Why this ranked” to see the evidence and scores."
              : hasEvents
                ? "Open the ranking details to check which signals matched at this time."
                : "Play the clip to check what appears on screen."}
          </small>
          <div className="cards">
            {rows.map((item) => {
              const { frame, transcript, keyword, ocr, bm25 } = item.matches;
              const caption = keyword || transcript || bm25;
              const shared =
                result.person && item.matches.face && item.matches.voice;
              const events = eventTypes.filter(
                (kind) =>
                  item.matches[kind] &&
                  !(shared && (kind === "face" || kind === "voice")),
              );
              const frame_ms =
                frame?.at ??
                ocr?.at ??
                (result.person?.pair ? item.matches.face?.at : undefined);
              // Older combined results used the preview start for frame slots.
              const timed =
                frame &&
                item.match_end_ms == null &&
                item.id?.startsWith(item.video_id + "/frame/")
                  ? {
                      ...item,
                      clip_start_ms: item.start_ms,
                      start_ms: frame.at,
                      match_end_ms: frame.at,
                    }
                  : item;
              const hit = { ...timed, frame_ms };
              const at = matchAt(hit);
              const link = root + "/video/" + item.video_id + "/review?at=";
              return (
                <section
                  key={item.id ?? item.video_id + item.start_ms}
                  className="panel card"
                >
                  <ClipLink hit={hit} api={api} to={link + at}>
                    <Preview api={api} video={item.video_id} at={at} />
                    <h2 style={{ marginTop: 12 }}>{item.title}</h2>
                  </ClipLink>
                  {frame_ms != null && (
                    <div>
                      <small>Matched frame {formatElapsed(at)}</small>
                    </div>
                  )}
                  {(frame_ms == null || hit.start_ms !== matchEnd(hit)) && (
                    <small>
                      {frame_ms != null && (caption ? "Caption " : "Interval ")}
                      {timeSpan(hit.start_ms, matchEnd(hit))}
                    </small>
                  )}
                  {(shared || events.length > 0) && (
                    <div className="row signal-labels">
                      {shared && (
                        <span className="alignment">
                          Face + voice · <bdi>{result.person?.label}</bdi>
                        </span>
                      )}
                      {events.map((kind) => (
                        <span className="alignment" key={kind}>
                          {kind === "face" && result.person?.pair
                            ? "Face labels"
                            : eventNames[kind]}{" "}
                          · <bdi>{item.matches[kind]?.text}</bdi>
                        </span>
                      ))}
                    </div>
                  )}
                  {item.alignment === "overlap" && !result.person?.pair && (
                    <span className="alignment">
                      {ocr
                        ? "Frame + on-screen text"
                        : caption
                          ? "Frame inside caption"
                          : "Frame during event"}
                    </span>
                  )}
                  {ocr && (
                    <p dir="auto">
                      <small>On-screen text · OCR</small>
                      <br />
                      {ocr.text}
                    </p>
                  )}
                  {item.excerpt && <p dir="auto">{item.excerpt}</p>}
                  {result.person?.topic &&
                    item.matches.voice &&
                    transcript &&
                    !keyword && (
                      <small>
                        Similar transcript during this voice turn. Speaker
                        attribution is unverified.
                      </small>
                    )}
                  <Clip api={api} hit={hit} />
                  {(ocr || item.matches.object || (frame && !caption)) && (
                    <ObjectLookup
                      category={item.matches.object?.text}
                      ocr={ocr?.text}
                    />
                  )}
                  {item.explanation ? (
                    <EvidenceScore
                      info={item.explanation}
                      link={(ms) => link + ms}
                      label="Why this ranked"
                    >
                      {result.joint &&
                        Object.entries(result.joint.facets).map(
                          ([key, value]) => (
                            <div className="row" key={key}>
                              <small>
                                {key} · {value}
                              </small>
                            </div>
                          ),
                        )}
                    </EvidenceScore>
                  ) : (
                    <details className="ranking">
                      <summary>Why this ranked</summary>
                      <small>
                        {result.constrained
                          ? "Ordered by frame similarity within the exact phrase."
                          : "Combined rank uses each channel’s position. Scores use different scales."}
                      </small>
                      {[frame, transcript, keyword, ocr, bm25].map(
                        (match, i) =>
                          match && (
                            <Link
                              className="row evidence-link"
                              key={i}
                              to={link + match.at}
                            >
                              <time>{formatElapsed(match.at)}</time>
                              <small>
                                {
                                  [
                                    "SigLIP 2",
                                    "BGE-M3",
                                    "Exact terms",
                                    "PP-OCRv4",
                                    "BM25 caption terms",
                                  ][i]
                                }
                                {i !== 2 && " · " + match.score.toFixed(3)}
                                {match.rank && " · #" + match.rank}
                              </small>
                            </Link>
                          ),
                      )}
                    </details>
                  )}
                </section>
              );
            })}
          </div>
        </>
      )}
    </>
  ));
  return {
    sections: visualPanel ? [combined, visualPanel] : [combined],
    scenes,
  };
}
