import { Clip } from "./Clip";
import { Link } from "react-router-dom";
import type { VisualResult } from "./FrameSearch";
import { ScanSearch } from "lucide-react";
export type Results = {
  items: Scene[];
  missing: string[];
  query_shortened?: boolean;
  visual?: VisualResult | null;
};
import { type Client } from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";
type Match = { at: number; score: number };
interface Scene {
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  matches: { frame?: Match; transcript?: Match };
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
  const transcripts =
    result?.items.filter((item) => item.matches.transcript) ?? [];
  return (
    <>
      {result.query_shortened && (
        <p>
          Similarity search used the first 160 characters. Transcript lookup
          used the full query.
        </p>
      )}
      {frames && (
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
                {language
                  ? " · Language filters apply to transcripts only"
                  : ""}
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
                      <Preview
                        api={api}
                        video={hit.video_id}
                        at={hit.start_ms}
                      />
                      <time>{formatElapsed(hit.start_ms)}</time>
                      <b dir="auto">{hit.title}</b>
                      <small>Visual similarity {hit.score.toFixed(3)}</small>
                    </Link>
                    <Clip api={api} hit={hit} />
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
              {frames.unindexed_video_count === 1 ? "video has" : "videos have"}{" "}
              no current frame index.{" "}
              <Link className="accent" to={root + "/player"}>
                Open a video to index its frames
              </Link>
            </p>
          )}
        </section>
      )}
      {result.missing.length > 0 && (
        <p>Unavailable channels · {result.missing.join(", ")}</p>
      )}
      {transcripts.length > 0 && (
        <>
          <h2>Related scenes</h2>
          <small>
            Ranked suggestions. Open the cited moment to check the match.
          </small>
          <div className="cards">
            {transcripts.map((item) => {
              const { frame, transcript } = item.matches;
              const at = frame?.at ?? transcript!.at;
              const link = root + "/video/" + item.video_id + "/review?at=";
              return (
                <section
                  key={item.video_id + item.start_ms}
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
                  {item.excerpt && <p dir="auto">{item.excerpt}</p>}
                  <Clip api={api} hit={item} />
                  {[frame, transcript].map(
                    (match, i) =>
                      match && (
                        <Link
                          className="row evidence-link"
                          key={i}
                          to={link + match.at}
                        >
                          <time>{formatElapsed(match.at)}</time>
                          <small>
                            {i ? "BGE-M3" : "SigLIP 2"} ·{" "}
                            {match.score.toFixed(3)}
                          </small>
                        </Link>
                      ),
                  )}
                </section>
              );
            })}
          </div>
        </>
      )}
    </>
  );
}
