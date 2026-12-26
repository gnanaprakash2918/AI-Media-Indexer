import { useState } from "react";
import type { Client } from "../../api/client";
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
} & ({ shared_ms: number } | { observations: [Observation, Observation] });

const previewCount = 5;

export function NearbyScenes({
  api,
  root,
  hits,
}: {
  api: Client;
  root: string;
  hits: ReviewScene[];
}) {
  const [expanded, setExpanded] = useState(false);
  const extra = hits.length - previewCount;
  return (
    <section className="nearby-scenes" aria-label="Nearby scenes to review">
      <h2>Nearby scenes to review</h2>
      <p>
        Ranked by scene similarity. These frames lack a shared face detection.
        Open a preview to check both people and the action.
      </p>
      <div className="nearby-grid">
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
              api={api}
              channel="visual"
              to={
                root + "/video/" + hit.video_id + "/review?at=" + hit.frame_ms
              }
            >
              <Preview api={api} video={hit.video_id} at={hit.frame_ms} />
              <b dir="auto">{hit.title}</b>
              <time>{formatElapsed(hit.frame_ms)}</time>
              <span className="nearby-track" aria-hidden="true">
                {observations.map((o) => (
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
