import { useState, useEffect } from "react";
import { useParams } from "react-router-dom";
import { useViewState } from "../../app/ViewHistory";
import { post } from "../../api/client";
import type { ToolProps } from "../tools/RecordingTool";
import { TrackResults, type TrackPage } from "../search/Tracks";
import { artifactNames, type Artifact, CatalogShelf } from "./RecordingShelf";

export function ArtifactPage(props: ToolProps) {
  const { video, kind } = useParams();
  if (!video || !kind || !Object.hasOwn(artifactNames, kind))
    return <p role="alert">Unknown recording artifact.</p>;
  return (
    <RecordingClips
      {...props}
      key={video + kind}
      source={video}
      kind={kind as Artifact}
    />
  );
}

function RecordingClips({
  api,
  root,
  source,
  kind,
}: ToolProps & { source: string; kind: Artifact }) {
  const [offset, move] = useViewState("artifacts.offset", 0);
  const [page, setPage] = useState<TrackPage>();
  const [attempt, retry] = useState(0);
  const [error, fail] = useState(false);
  const limit = 12;
  useEffect(() => {
    const request = new AbortController();
    const signal = request.signal;
    fail(false);
    setPage(undefined);
    api<{ tracks: TrackPage }>("/search", {
      ...post({
        query:
          kind === "object"
            ? "detected objects"
            : artifactNames[kind].toLowerCase(),
        mode: "fast",
        limit,
        offset,
        filters: { video_ids: [source], channels: [kind] },
      }),
      signal,
    })
      .then(({ tracks }) => {
        if (
          !tracks ||
          !tracks.items.every(
            (hit) => hit.video_id === source && hit.kind === kind,
          )
        )
          throw new Error("Invalid artifact page");
        if (!signal.aborted) setPage(tracks);
      })
      .catch(() => {
        if (!signal.aborted) fail(true);
      });
    return () => request.abort();
  }, [api, source, kind, offset, attempt]);
  return (
    <section>
      <h1>{artifactNames[kind]}</h1>
      <CatalogShelf api={api} root={root} source={source} kind={kind} />
      {error ? (
        <p role="alert">
          Could not load this recording’s clips.{" "}
          <button onClick={() => retry((n) => n + 1)}>Retry</button>
        </p>
      ) : !page ? (
        <p role="status">Loading clips…</p>
      ) : (
        <>
          <TrackResults api={api} root={root} page={page} />
          {(offset > 0 || page.more) && (
            <div className="row">
              <button disabled={!offset} onClick={() => move(offset - limit)}>
                Previous clips
              </button>
              <span>Page {offset / limit + 1}</span>
              <button
                disabled={!page.more}
                onClick={() => move(offset + limit)}
              >
                Next clips
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}
