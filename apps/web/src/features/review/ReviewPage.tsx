import { useState, useRef, useEffect } from "react";
import { useParams, useSearchParams, Link } from "react-router-dom";
import { formatElapsed, parseElapsed } from "./clock";
import type { Client } from "../../api/client";
interface Cue {
  version: number;
  id: string;
  start_ms: number;
  end_ms: number;
  text: string;
  language: string;
}
interface Props {
  epoch: string;
  editable: boolean;
  api: Client;
  root: string;
  prefix: string;
}
interface Playback {
  asset_id: string;
  duration_ms: number;
}
import { CorrectionForm } from "./CorrectionForm";
export function ReviewPage({ api, root, prefix, editable, epoch }: Props) {
  const { video } = useParams();
  const [params] = useSearchParams();
  const at = Number(params.get("at") ?? 0);
  const media = useRef<HTMLVideoElement>(null);
  const [clock, setClock] = useState(at);
  const [entry, setEntry] = useState("");
  const [data, setData] = useState<{ manifest: Playback; cues: Cue[] }>();
  const [error, setError] = useState("");
  const [captions, showCaptions] = useState(true);
  const [filter, setFilter] = useState("");
  const [bracket, setBracket] = useState("");
  const [pending, setPending] = useState(false);
  const frameToken = useRef(0);
  useEffect(() => {
    const controller = new AbortController();
    const options = { signal: controller.signal };
    setData(undefined);
    Promise.all([
      api<Playback>("/videos/" + video + "/playback", options),
      api<{ items: Cue[] }>("/videos/" + video + "/window", options),
    ])
      .then(([manifest, window]) => {
        if (!Number.isSafeInteger(at) || at < 0 || at >= manifest.duration_ms)
          throw Error();
        if (!controller.signal.aborted)
          setData({ manifest, cues: window.items });
      })
      .catch(() => {
        if (!controller.signal.aborted) setError("This item is unavailable");
      });
    return () => controller.abort();
  }, [api, video, at]);
  async function step(direction: string) {
    media.current?.pause();
    const token = ++frameToken.current;
    setPending(true);
    try {
      const result = await api<{
        elapsed_ms: number;
        brackets?: { lower: number | null; upper: number; present: boolean }[];
      }>(
        "/videos/" +
          video +
          "/frame?at_ms=" +
          clock +
          "&direction=" +
          direction,
      );
      if (token !== frameToken.current) return;
      if (result.brackets) {
        const change = result.brackets.find(
          (b) => b.present && b.lower !== null,
        );
        setBracket(
          change && change.lower !== null
            ? formatElapsed(change.lower) +
                " – " +
                formatElapsed(change.upper) +
                " · " +
                (change.upper - change.lower) +
                " ms"
            : "No measured onset in this window",
        );
      } else seek(result.elapsed_ms);
    } catch {
      if (token === frameToken.current) setError("Frame unavailable");
    } finally {
      setPending(false);
    }
  }
  function seek(ms: number) {
    frameToken.current++;
    setBracket("");
    if (!media.current || !data || ms < 0 || ms >= data.manifest.duration_ms)
      return;
    media.current.currentTime = ms / 1000;
    setClock(ms);
  }
  const active = (cue: Cue) => cue.start_ms <= clock && clock < cue.end_ms;
  return (
    <>
      <div className="row">
        <h1>Review moment</h1>
        <Link className="end" to={root + "/search"}>
          Back to search
        </Link>
      </div>
      {error && <p role="alert">{error}</p>}
      {data && (
        <>
          <div className="review">
            <section className="panel">
              <div className="stage">
                <video
                  controls
                  playsInline
                  ref={media}
                  src={"/api/v1" + prefix + "/media/" + data.manifest.asset_id}
                  onLoadedMetadata={() => seek(at)}
                  onTimeUpdate={(e) =>
                    setClock(Math.floor(e.currentTarget.currentTime * 1000))
                  }
                  onError={() => {
                    setData(undefined);
                    setError("Playback unavailable");
                  }}
                />
                {captions &&
                  data.cues.filter(active).map((c) => (
                    <span key={c.id} dir="auto" className="caption">
                      {c.text}
                    </span>
                  ))}
              </div>
              <div className="card row">
                <time className="timecode">{formatElapsed(clock)}</time>
                <button
                  disabled={pending || clock === 0}
                  onClick={() => step("previous")}
                >
                  Previous frame
                </button>
                <button disabled={pending} onClick={() => step("next")}>
                  Next frame
                </button>
                <button onClick={() => seek(Math.max(clock - 5000, 0))}>
                  −5 s
                </button>
                <button
                  onClick={() =>
                    seek(Math.min(clock + 5000, data.manifest.duration_ms - 1))
                  }
                >
                  +5 s
                </button>
                <button
                  aria-pressed={captions}
                  onClick={() => showCaptions(!captions)}
                >
                  Captions
                </button>
              </div>
            </section>
            <aside className="panel card">
              <h2>Evidence</h2>
              <p>Supplied subtitles · Cue timing</p>
              <form
                className="stack"
                onSubmit={(e) => {
                  e.preventDefault();
                  try {
                    const ms = parseElapsed(entry);
                    if (ms >= data.manifest.duration_ms) throw Error();
                    seek(ms);
                    setError("");
                  } catch {
                    setError(
                      "Enter a valid elapsed time inside this recording",
                    );
                  }
                }}
              >
                <input
                  aria-label="Source time"
                  placeholder="HH:MM:SS.mmm"
                  value={entry}
                  onChange={(e) => setEntry(e.target.value)}
                />
                <button>Go to time</button>
              </form>
              <hr />
              <button disabled={pending} onClick={() => step("refine")}>
                Refine color change
              </button>
              <p role="status">{bracket}</p>
              {editable &&
                data.cues
                  .slice(0, 1)
                  .map((c) => (
                    <CorrectionForm
                      key={c.id + ":" + c.version}
                      api={api}
                      cue={c}
                      epoch={epoch}
                      onChange={(text, version) =>
                        setData({
                          ...data,
                          cues: data.cues.map((row) =>
                            row === c ? { ...c, text, version } : row,
                          ),
                        })
                      }
                    />
                  ))}
            </aside>
          </div>
          <section className="panel card">
            <h2>Timeline</h2>
            <input
              type="range"
              min="0"
              max={data.manifest.duration_ms - 1}
              step="1"
              value={clock}
              aria-label="Elapsed time"
              onChange={(e) => seek(+e.target.value)}
            />
            <h2>Transcript</h2>
            <input
              type="search"
              aria-label="Filter transcript"
              value={filter}
              placeholder="Filter transcript"
              onChange={(e) => setFilter(e.target.value)}
            />
            {data.cues
              .filter((c) =>
                c.text.toLocaleLowerCase().includes(filter.toLocaleLowerCase()),
              )
              .map((c) => (
                <button
                  key={c.id}
                  aria-pressed={active(c)}
                  onClick={() => seek(c.start_ms)}
                >
                  <time>{formatElapsed(c.start_ms)}</time>
                  <span dir="auto" lang={c.language}>
                    {c.text}
                  </span>
                </button>
              ))}
          </section>
        </>
      )}
    </>
  );
}
