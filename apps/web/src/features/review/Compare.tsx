import { useRef, useEffect, useState } from "react";
import { ScanSearch, Play } from "lucide-react";
import { post, type Client } from "../../api/client";
import { formatElapsed } from "./clock";

import { EvidenceScore, type Explanation } from "../search/EvidenceScore";
interface Match {
  explanation?: Explanation;
  start_ms: number;
  score: number;
  unique_samples: number;
  channel: string;
  indexed?: boolean;
}
export function Compare({
  api,
  video,
  seek,
}: {
  api: Client;
  video: string;
  seek: (time: number) => void;
}) {
  const [query, setQuery] = useState("");
  const [channel, setChannel] = useState("image");
  const [result, setResult] = useState<Match>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState(false);
  const active = useRef(new AbortController());
  useEffect(() => () => active.current.abort(), []);
  function reset() {
    active.current.abort();
    setPending(false);
    setError(false);
    setResult(undefined);
  }
  async function compare() {
    reset();
    const controller = (active.current = new AbortController());
    setPending(true);
    try {
      const match = await api<Match>("/videos/" + video + "/similar", {
        ...post({ channel, query }),
        signal: controller.signal,
      });
      if (!controller.signal.aborted) setResult(match);
    } catch {
      if (!controller.signal.aborted) setError(true);
    } finally {
      if (!controller.signal.aborted) setPending(false);
    }
  }
  return (
    <section className="panel card comparison">
      <h2 className="row">
        <ScanSearch size={19} className="accent" />
        Find similar moments
      </h2>
      <p>
        Search the saved frame index or compare transcript cues. Older
        recordings without an index use up to 28 samples. Processing stays on
        this device.
      </p>
      <form
        className="row"
        onChange={reset}
        onSubmit={(e) => {
          e.preventDefault();
          void compare();
        }}
      >
        <input
          aria-label="Describe a moment"
          value={query}
          maxLength={160}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={
            channel === "image" ? "A solid blue screen" : "A blue light"
          }
          dir="auto"
        />
        <select
          value={channel}
          onChange={(e) => setChannel(e.target.value)}
          aria-label="Compare with"
        >
          <option value="image">Video frames</option>
          <option value="subtitle">Subtitles</option>
        </select>
        <button className="primary" disabled={!query.trim() || pending}>
          Compare samples
        </button>
      </form>
      {pending && (
        <p role="status">Comparing locally… The first run loads the model.</p>
      )}
      {error && (
        <p role="alert">
          Comparison unavailable. Check the local model setup and try a shorter
          description.
        </p>
      )}
      {result && (
        <div className="row match">
          <button onClick={() => seek(result.start_ms)}>
            <Play size={15} />
            {result.channel === "image" ? "SigLIP 2" : "BGE-M3"}{" "}
            <time className="timecode">{formatElapsed(result.start_ms)}</time>
          </button>
          <small>
            Cosine similarity {result.score.toFixed(3)} ·{" "}
            {result.indexed
              ? "Searched " + result.unique_samples + " indexed frames"
              : result.unique_samples === 1
                ? "Only one distinct sample"
                : "Closest of " +
                  result.unique_samples +
                  " distinct samples"}{" "}
            · Verify in playback
          </small>
          <EvidenceScore info={result.explanation} />
        </div>
      )}
    </section>
  );
}
