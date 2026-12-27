import { SearchActivity, useSearchActivity } from "./SearchActivity";
import { ranked } from "./resultOrder";
import { groupFrames } from "./clipBounds";
import { useSearchResult, useViewState } from "../../app/ViewHistory";
import { Clip, ClipLink } from "./Clip";
import { EvidenceScore, type Explanation } from "./EvidenceScore";
import { useState, useEffect, useRef } from "react";
import { Search } from "lucide-react";
import { post, RequestError, type Client } from "../../api/client";
import { Preview } from "../library/Preview";
import { formatElapsed } from "../review/clock";

export interface VisualResult {
  next_cursor?: string | null;
  frame_count: number;
  individual_frames?: boolean;
  video_count?: number;
  unindexed_video_count?: number;
  items: {
    title: string;
    start_ms: number;
    clip_start_ms: number;
    end_ms: number;
    video_id: string;
    visual_group?: number;
    score: number;
    explanation?: Explanation;
  }[];
}

interface ClipResult extends Omit<VisualResult, "frame_count"> {
  clip_count: number;
  checked: number;
  model: string;
}

function ClipSummary({ result }: { result: ClipResult }) {
  if (!result.clip_count)
    return (
      <p role="status">
        No indexed clips in this selection. Choose Reindex on the dashboard or
        search Video frames.
      </p>
    );
  return (
    <div role="status">
      <p>
        {result.clip_count.toLocaleString()} clips searched · {result.checked}{" "}
        checked · {result.items.length} matched
      </p>
      {!result.items.length && (
        <p>
          No checked clip matched the full description. Try a broader
          description or search individual frames.
        </p>
      )}
      {!!result.unindexed_video_count && (
        <p>
          Recordings without a clip index were skipped (
          {result.unindexed_video_count}).
        </p>
      )}
      <small>
        {result.model} · Qwen3-VL reranker. Scores show relative relevance.
        Confirm the action in the preview.
      </small>
    </div>
  );
}
export function FrameSearch({
  api,
  root,
  initial = "",
  video,
  clips = false,
}: {
  api: Client;
  root: string;
  initial?: string;
  video?: string;
  clips?: boolean;
}) {
  const slot = clips ? "clips" : "frames";
  const [query, setQuery] = useViewState(slot + ".query" + video, () =>
    initial.replace(/["“”]/g, "").slice(0, clips ? 160 : 4096),
  );
  const active = useRef<AbortController | null>(null);
  useEffect(() => {
    return () => active.current?.abort();
  }, []);
  const [result, setResult] = useSearchResult<VisualResult | ClipResult>(
    slot,
    JSON.stringify([video, query]),
  );
  const activity = useSearchActivity(slot, !!result);
  const [pending, wait] = useState(false);
  const [ungroup, setUngroup] = useState(false);
  const individualFrames = result?.individual_frames ?? ungroup;
  const [error, warn] = useState("");
  function stop() {
    active.current?.abort();
    activity.clear();
    wait(false);
  }
  function reset() {
    stop();
    warn("");
    setResult(undefined);
  }
  async function search(
    cursor?: string | null,
    all = false,
    individual = !!cursor && !!result?.individual_frames,
  ) {
    active.current?.abort();
    activity.start(slot);
    const ac = (active.current = new AbortController());
    wait(true);
    warn("");
    if (!cursor) setResult(undefined);
    try {
      let prior = cursor ? result : undefined;
      for (;;) {
        const data = await api<VisualResult | ClipResult>("/search/" + slot, {
          ...post({
            query,
            video_id: video || null,
            cursor,
            ...(individual ? { individual_frames: true } : {}),
            ...(all && cursor ? { bulk: true } : {}),
          }),
          signal: ac.signal,
        });
        if (ac.signal.aborted) return;
        if (prior) {
          data.items = prior.items.concat(data.items);
          if ("checked" in prior && "checked" in data)
            data.checked += prior.checked;
        }
        setResult(data);
        if (!all || !data.next_cursor || data.next_cursor === cursor) break;
        prior = data;
        cursor = data.next_cursor;
      }
      activity.finish();
    } catch (e) {
      if (!ac.signal.aborted) {
        activity.finish();
        if (
          cursor &&
          e instanceof RequestError &&
          [401, 403, 409].includes(e.status)
        ) {
          setResult(undefined);
          warn(
            "The library or search results changed. Search again for current matches.",
          );
          return;
        }
        warn(
          !clips
            ? "Frame search unavailable. Check the local encoder in Settings or try a shorter description."
            : e instanceof RequestError && e.status === 429
              ? "Another local video check is running. Try again when it finishes."
              : e instanceof RequestError && e.status === 409
                ? "The library changed. Search again to check the current clips."
                : "Clip search is unavailable. Check the local clip models and CLIP_MODEL setting, or use Video frames.",
        );
      }
    } finally {
      if (!ac.signal.aborted) wait(false);
    }
  }
  return (
    <>
      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          search();
        }}
      >
        <div className="search-field">
          <input
            aria-label={clips ? "Describe an action" : "Describe a scene"}
            aria-keyshortcuts="/"
            dir="auto"
            placeholder={
              clips
                ? "Describe an action, like someone pouring tea"
                : "Describe a scene, object or setting"
            }
            maxLength={clips ? 160 : 4096}
            value={query}
            onChange={(e) => {
              reset();
              setQuery(e.target.value);
            }}
            disabled={pending}
          />
          <button
            className="primary"
            aria-label={clips ? "Search clips" : "Search frames"}
            disabled={!query.trim() || pending}
          >
            <Search size={20} />
          </button>
        </div>
        <p>
          {clips
            ? "Search overlapping four-second clips. The local model checks actions across multiple frames. This takes longer than frame search."
            : "SigLIP 2 compares your description with indexed frames. Open a result to verify it in context."}
        </p>
        <SearchActivity
          key={activity.run?.started}
          run={activity.run}
          stop={stop}
          failed={!!error}
        />
        {error && <p role="alert">{error}</p>}
      </form>
      {result && (
        <>
          {"clip_count" in result ? (
            <ClipSummary result={result} />
          ) : (
            <p role="status">
              {result.frame_count
                ? result.individual_frames
                  ? result.items.length +
                    " of " +
                    result.frame_count +
                    " indexed frames loaded, including weak similarities."
                  : result.frame_count + " frames searched · Closest matches"
                : "No indexed frames yet. Choose Reindex on the dashboard."}
              {!!result.unindexed_video_count && (
                <>
                  {" "}
                  {result.unindexed_video_count}{" "}
                  {result.unindexed_video_count === 1
                    ? "recording has"
                    : "recordings have"}{" "}
                  no compatible frame index.
                </>
              )}
            </p>
          )}
          {"frame_count" in result &&
            (result.items.length > 1 ||
              (result.individual_frames != null && result.frame_count > 0)) && (
              <label className="row">
                <input
                  type="checkbox"
                  checked={individualFrames}
                  disabled={pending}
                  onChange={(e) => {
                    if (result.individual_frames == null)
                      setUngroup(e.target.checked);
                    else void search(undefined, false, e.target.checked);
                  }}
                />
                Show individual frames
              </label>
            )}
          <div className="cards">
            {(clips || individualFrames
              ? ranked(result.items)
              : groupFrames(ranked(result.items))
            ).map((item) => {
              const r = clips ? { ...item, match_end_ms: item.end_ms } : item;
              return (
                <article
                  className="panel card"
                  key={r.video_id + ":" + r.start_ms}
                >
                  <ClipLink
                    hit={r}
                    api={api}
                    channel="visual"
                    to={
                      root + "/video/" + r.video_id + "/review?at=" + r.start_ms
                    }
                  >
                    <Preview api={api} video={r.video_id} at={r.start_ms} />
                    <h2 style={{ marginTop: 12 }}>{r.title}</h2>
                    <time>
                      {formatElapsed(r.start_ms)}
                      {clips && " – " + formatElapsed(r.end_ms)}
                    </time>{" "}
                    {clips ? (
                      <small>· Clip score {r.score.toFixed(3)}</small>
                    ) : (
                      !r.explanation && (
                        <small>· Similarity {r.score.toFixed(3)}</small>
                      )
                    )}
                  </ClipLink>
                  <EvidenceScore info={r.explanation} />
                  <Clip api={api} hit={r} channel="visual" />
                </article>
              );
            })}
          </div>
          {result.next_cursor && (
            <nav className="row" aria-label="More visual results">
              <button
                type="button"
                disabled={pending}
                onClick={() => void search(result.next_cursor)}
              >
                {clips ? "Check more clips" : "Load more frames"}
              </button>
              {!clips && result.individual_frames != null && (
                <button
                  type="button"
                  disabled={pending}
                  onClick={() => void search(result.next_cursor, true)}
                >
                  {individualFrames ? "Load all frames" : "Load all scenes"}
                </button>
              )}
            </nav>
          )}
        </>
      )}
    </>
  );
}
