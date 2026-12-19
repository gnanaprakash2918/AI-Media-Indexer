import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { type Client, post } from "../../api/client";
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
  query,
  language,
}: {
  api: Client;
  root: string;
  query: string;
  language: string;
}) {
  const [result, set] = useState<{ items: Scene[]; missing: string[] }>();
  const [error, fail] = useState(false);
  useEffect(() => {
    const ac = new AbortController();
    api<{ items: Scene[]; missing: string[] }>("/search/related", {
      ...post({ query, language }),
      signal: ac.signal,
    })
      .then(set)
      .catch(() => {
        if (!ac.signal.aborted) fail(true);
      });
    return () => ac.abort();
  }, [api, query, language]);
  if (error)
    return (
      <p role="alert">
        Semantic results unavailable. Literal results are still shown.
      </p>
    );
  if (!result)
    return (
      <p role="status">Checking video frames and multilingual transcripts…</p>
    );
  return (
    <>
      {result.missing.length > 0 && (
        <p>Unavailable channels · {result.missing.join(", ")}</p>
      )}
      {result.items.length > 0 && (
        <>
          <h2>Related scenes</h2>
          <small>
            Ranked suggestions. Open the cited moment to check the match.
          </small>
          <div className="cards">
            {result.items.map((item) => {
              const { frame, transcript } = item.matches;
              const at = frame?.at ?? transcript!.at;
              const link = root + "/video/" + item.video_id + "/review?at=";
              return (
                <article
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
                </article>
              );
            })}
          </div>
        </>
      )}
    </>
  );
}
