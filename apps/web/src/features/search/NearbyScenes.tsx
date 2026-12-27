import { useState } from "react";
import type { Client } from "../../api/client";
import type { components } from "../../api/generated";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";
import { ClipLink } from "./Clip";

type Observation = { label: string; at: number };
export type ReviewScene = {
  video_id: string;
  title: string;
  start_ms: number;
  end_ms: number;
  frame_ms: number;
} & ({ shared_ms: number } | { observations: Observation[] });

const previewCount = 5;

export function NearbyScenes({
  api,
  root,
  hits,
  best,
}: {
  api: Client;
  root: string;
  hits: ReviewScene[];
  best?: components["schemas"]["SceneMatch"] | null;
}) {
  return (
    <>
      {best && <SceneList api={api} root={root} hits={[best]} primary />}
      {hits.length > 0 && <SceneList api={api} root={root} hits={hits} />}
    </>
  );
}

function SceneList({
  api,
  root,
  hits,
  primary = false,
}: {
  api: Client;
  root: string;
  hits: ReviewScene[];
  primary?: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const extra = hits.length - previewCount;
  const single = hits.every(
    (hit) => "observations" in hit && hit.observations.length === 1,
  );
  return (
    <section
      className="nearby-scenes"
      aria-label={primary ? "Best scene match" : "Nearby scenes to review"}
    >
      <h2>
        {primary
          ? "Best scene match"
          : single
            ? hits.length === 1
              ? "Possible scene"
              : "Possible scenes"
            : "Nearby scenes to review"}
      </h2>
      <p>
        {primary
          ? "The local model found the action in this sequence. Check who took part using the face observations below."
          : single
            ? "The scene starts before the face label appears. Play the clip to check who took part."
            : "Ranked by scene similarity. These frames lack a shared face detection. Open a preview to check both people and the action."}
      </p>
      <div
        className={
          primary || single ? "nearby-grid scene-window" : "nearby-grid"
        }
      >
        {(expanded ? hits : hits.slice(0, previewCount)).map((hit) => {
          const observations =
            "observations" in hit
              ? hit.observations
              : [{ label: "Both labels", at: hit.shared_ms }];
          const position = (ms: number) => ({
            left:
              (100 * (ms - hit.start_ms)) / (hit.end_ms - hit.start_ms) + "%",
          });
          return (
            <ClipLink
              key={hit.video_id + "/" + hit.frame_ms}
              className="nearby-scene"
              hit={hit}
              startAtScene={primary || single}
              api={api}
              channel="visual"
              to={
                root + "/video/" + hit.video_id + "/review?at=" + hit.frame_ms
              }
            >
              <Preview api={api} video={hit.video_id} at={hit.frame_ms} />
              <b dir="auto">{hit.title}</b>
              {primary || single ? (
                <>
                  <time>
                    Play from {formatElapsed(hit.start_ms)} to{" "}
                    {formatElapsed(hit.end_ms)}
                  </time>
                  <small>Preview frame {formatElapsed(hit.frame_ms)}</small>
                </>
              ) : (
                <time>{formatElapsed(hit.frame_ms)}</time>
              )}
              <span className="nearby-track" aria-hidden="true">
                {observations
                  .filter((o) => o.at >= hit.start_ms && o.at <= hit.end_ms)
                  .map((o) => (
                    <i key={o.at} style={position(o.at)} />
                  ))}
                <i className="scene-point" style={position(hit.frame_ms)} />
              </span>
              {observations.map((o) => (
                <small key={o.at}>
                  <bdi>{o.label}</bdi> at {formatElapsed(o.at)}
                </small>
              ))}
            </ClipLink>
          );
        })}
      </div>
      {extra > 0 && (
        <button
          aria-expanded={expanded}
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded
            ? "Show fewer scenes"
            : `Show ${extra} more ${extra === 1 ? "scene" : "scenes"} to review`}
        </button>
      )}
    </section>
  );
}
