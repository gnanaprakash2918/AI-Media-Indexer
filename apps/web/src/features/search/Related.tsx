import { Clip } from "./Clip";
import { EvidenceScore, type Explanation } from "./EvidenceScore";
import { Link } from "react-router-dom";
import type { VisualResult } from "./FrameSearch";
import { ScanSearch } from "lucide-react";
export type Results = {
  items: Scene[];
  missing: string[];
  query_shortened?: boolean;
  constrained?: boolean;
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
interface Scene {
  explanation?: Explanation;
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  matches: Partial<
    Record<keyof typeof eventNames, Match & { text: string }>
  > & {
    frame?: Match;
    transcript?: Match;
    keyword?: Match;
    ocr?: Match & { text: string };
  };
  id?: string;
  rank_score: number;
  alignment?: "overlap" | "single";
  excerpt?: string;
}
export function Related({
  api,
  root,
  result,
  language,
}: {
  api: Client;
  root: string;
  result: Results;
  language: string;
}) {
  const frames = result.visual;
  const scenes = result.items.filter(
    ({ matches: m }) =>
      m.ocr ||
      m.transcript ||
      (m.keyword && m.frame) ||
      eventTypes.some((kind) => m[kind]),
  );
  const hasEvents = scenes.some((s) => eventTypes.some((k) => s.matches[k]));
  const visualPanel = frames && !result.constrained && (
    <section className="visual-results" aria-label="Visual matches">
      <div className="row">
        <ScanSearch size={20} />
        <h2>Visual matches</h2>
        <small className="end">SigLIP 2</small>
      </div>
      {frames.frame_count ? (
        <>
          <p role="status">
            {frames.frame_count.toLocaleString()} frames searched across{" "}
            {frames.video_count}{" "}
            {frames.video_count === 1 ? "recording" : "recordings"}
            {language ? " · Language filters apply to transcripts only" : ""}
          </p>
          <div className="frame-strip">
            {frames.items.map((hit) => (
              <article key={hit.video_id + "/" + hit.start_ms}>
                <Link
                  className="frame-match"
                  to={
                    root +
                    "/video/" +
                    hit.video_id +
                    "/review?at=" +
                    hit.start_ms
                  }
                >
                  <Preview api={api} video={hit.video_id} at={hit.start_ms} />
                  <time>{formatElapsed(hit.start_ms)}</time>
                  <b dir="auto">{hit.title}</b>
                  {!hit.explanation && (
                    <small>Visual similarity {hit.score.toFixed(3)}</small>
                  )}
                </Link>
                <EvidenceScore info={hit.explanation} />
                <Clip api={api} hit={hit} channel="visual" />
              </article>
            ))}
          </div>
        </>
      ) : (
        <p role="status">No searchable video frames in this selection.</p>
      )}
      {!!frames.unindexed_video_count && (
        <p>
          {frames.unindexed_video_count}{" "}
          {frames.unindexed_video_count === 1 ? "video has" : "videos have"} no
          current frame index.{" "}
          <Link className="accent" to={root + "/player"}>
            Open a video to index its frames
          </Link>
        </p>
      )}
    </section>
  );
  return (
    <>
      {result.more_screen_text && !result.limited_channels?.length && (
        <p>
          Screen text ranking uses the first 100 matching intervals. Narrow the
          search to a recording to see more.
        </p>
      )}
      {result.query_shortened && (
        <p>
          Similarity search used the first 160 characters. Transcript lookup
          used the full query.
        </p>
      )}
      {!hasEvents && visualPanel}
      {!!result.limited_channels?.length && (
        <p role="status">
          Showing a limited selection of {result.limited_channels.join(", ")}{" "}
          matches. Narrow the recording or search the channel directly.
        </p>
      )}
      {result.missing.length > 0 && (
        <p>Unavailable channels · {result.missing.join(", ")}</p>
      )}
      {result.constrained && (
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
      {scenes.length > 0 && (
        <>
          <h2>
            {result.constrained
              ? "Scene + speech"
              : hasEvents
                ? "Combined matches"
                : "Related scenes"}
          </h2>
          <small>
            {hasEvents
              ? "Open the ranking details to see which signals matched at this time. Captions and detector labels can be wrong."
              : "Similarity suggests a match. Play the clip to check what appears on screen."}
          </small>
          <div className="cards">
            {scenes.map((item) => {
              const { frame, transcript, keyword, ocr } = item.matches;
              const events = eventTypes.filter((kind) => item.matches[kind]);
              const at =
                ocr?.at ?? frame?.at ?? transcript?.at ?? item.start_ms;
              const link = root + "/video/" + item.video_id + "/review?at=";
              return (
                <section
                  key={item.id ?? item.video_id + item.start_ms}
                  className="panel card"
                >
                  <Link to={link + at}>
                    <Preview api={api} video={item.video_id} at={at} />
                    <h2 style={{ marginTop: 12 }}>{item.title}</h2>
                  </Link>
                  <small>
                    {formatElapsed(item.start_ms).slice(0, -4)} –{" "}
                    {formatElapsed(item.end_ms).slice(0, -4)}
                  </small>
                  {events.length > 0 && (
                    <div className="row signal-labels">
                      {events.map((kind) => (
                        <span className="alignment" key={kind}>
                          {eventNames[kind]} · {item.matches[kind]?.text}
                        </span>
                      ))}
                    </div>
                  )}
                  {item.alignment === "overlap" && (
                    <span className="alignment">
                      {ocr
                        ? "Frame + on-screen text"
                        : transcript || keyword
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
                  <Clip api={api} hit={item} />
                  {item.explanation ? (
                    <EvidenceScore
                      info={item.explanation}
                      link={(ms) => link + ms}
                      label="Why this ranked"
                    />
                  ) : (
                    <details className="ranking">
                      <summary>Why this ranked</summary>
                      <small>
                        {result.constrained
                          ? "Ordered by frame similarity within the exact phrase."
                          : "Combined rank uses each channel’s position. Scores use different scales."}
                      </small>
                      {[frame, transcript, keyword, ocr].map(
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
      {hasEvents && visualPanel}
    </>
  );
}
