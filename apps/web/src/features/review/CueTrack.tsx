import { formatElapsed } from "./clock";
import { Captions } from "lucide-react";
import { useState } from "react";
import { SeekPreview } from "./SeekPreview";

interface TrackProps {
  previews?: string;
  duration: number;
  clock: number;
  cues: { id: string; start_ms: number; end_ms: number }[];
  seek: (ms: number) => void;
}

export function CueTrack({
  duration,
  clock,
  cues,
  seek,
  previews,
}: TrackProps) {
  const [hover, setHover] = useState<number>();
  const percent = (ms: number) =>
    Math.min(100, Math.max(0, (100 * ms) / duration)) + "%";
  return (
    <section className="cue-track" aria-label="Timeline">
      <div className="row">
        <Captions size={18} />
        <h2>Timeline</h2>
        <small className="end">
          {cues.length} subtitle {cues.length === 1 ? "cue" : "cues"}
        </small>
      </div>
      <div className="seek-bar">
        {previews && hover !== undefined && (
          <SeekPreview
            key={previews}
            base={previews}
            at={hover}
            duration={duration}
          />
        )}
        <input
          type="range"
          min="0"
          max={duration - 1}
          step="1"
          value={Math.min(duration - 1, clock)}
          aria-label="Elapsed time"
          aria-valuetext={formatElapsed(clock)}
          onPointerMove={(e) => {
            if (!previews) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ms = Math.floor(
              ((e.clientX - rect.left) / rect.width) * duration,
            );
            setHover(Math.min(duration - 1, Math.max(0, ms)));
          }}
          onPointerLeave={() => setHover(undefined)}
          onPointerCancel={() => setHover(undefined)}
          onBlur={() => setHover(undefined)}
          onChange={(event) => seek(+event.target.value)}
        />
      </div>
      <div className="rail">
        {cues.map((cue, index) => (
          <button
            type="button"
            key={cue.id}
            aria-label={"Jump to cue " + (index + 1)}
            title={
              formatElapsed(cue.start_ms) + " – " + formatElapsed(cue.end_ms)
            }
            aria-pressed={cue.start_ms <= clock && clock < cue.end_ms}
            onClick={() => seek(cue.start_ms)}
            style={{
              left: percent(cue.start_ms),
              width: percent(cue.end_ms - cue.start_ms),
            }}
          />
        ))}
        <span className="playhead" style={{ left: percent(clock) }} />
      </div>
      <div className="ticks timecode" aria-hidden="true">
        {[0, 1, 2, 3, 4].map((n) => (
          <span key={n}>
            {formatElapsed(Math.floor((duration * n) / 4)).slice(3, 11)}
          </span>
        ))}
      </div>
    </section>
  );
}
