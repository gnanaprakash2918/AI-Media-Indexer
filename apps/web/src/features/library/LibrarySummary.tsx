import { memo, useLayoutEffect, useRef } from "react";
import { formatElapsed } from "../review/clock";
import "./library-motion.css";

type Props = {
  count?: number;
  duration: number;
  frames: number;
  filtering: boolean;
};

// Key by place from the right. Unchanged digits and separators stay still.
const Odometer = memo(function Odometer({ value }: { value: string }) {
  const last = useRef("");
  useLayoutEffect(() => {
    last.current = value;
  }, [value]);
  return (
    <b>
      {Array.from(value, (char, i) => {
        if (!/[0-9]/.test(char)) return char;
        const place = value.length - i;
        const previous = last.current.at(-place);
        return (
          <span className="digit" key={place + ":" + char}>
            <span
              data-from={previous && /[0-9]/.test(previous) ? previous : "0"}
              style={{ animationDelay: Math.min(i, 8) * 28 + "ms" }}
            >
              {char}
            </span>
          </span>
        );
      })}
    </b>
  );
});
export function LibrarySummary({ count, duration, frames, filtering }: Props) {
  return (
    <section
      className="summary"
      aria-label="Visible recording summary"
      aria-busy={count == null}
    >
      <div>
        <small>{filtering ? "Matching recordings" : "Total recordings"}</small>
        <Odometer value={count?.toLocaleString() ?? "—"} />
        <svg viewBox="0 0 84 64" aria-hidden="true">
          <rect
            className="reel-back"
            x="29"
            y="7"
            width="48"
            height="34"
            rx="6"
            opacity=".4"
          />
          <rect
            className="reel-middle"
            x="20"
            y="15"
            width="48"
            height="34"
            rx="6"
            opacity=".65"
          />
          <rect x="11" y="23" width="48" height="34" rx="6" />
          <path className="reel-play" d="M31 33v14l12-7Z" fill="currentColor" />
        </svg>
      </div>
      <div>
        <small>Total duration</small>
        <Odometer
          value={count == null ? "—" : formatElapsed(duration).slice(0, -4)}
        />
        <svg viewBox="0 0 84 64" aria-hidden="true">
          <circle
            cx="42"
            cy="32"
            r="29"
            strokeDasharray="1 5.07"
            opacity=".65"
            fill="none"
          />
          <circle cx="42" cy="32" r="22" />
          <path className="clock-minute" d="M42 32V18" />
          <path className="clock-hour" d="M42 32l10 6" />
          <circle cx="42" cy="32" r="2" fill="currentColor" />
        </svg>
      </div>
      <div>
        <small>Indexed frames</small>
        <Odometer value={count == null ? "—" : frames.toLocaleString()} />
        <svg viewBox="0 0 84 64" aria-hidden="true">
          <path
            className="frame-corners"
            d="M11 20V9h12m38 0h12v11M11 44v11h12m38 0h12V44"
            fill="none"
          />
          {[19, 36, 53].map((x) => (
            <rect
              key={x}
              x={x}
              y="17"
              width="12"
              height="30"
              rx="2"
              opacity=".65"
            />
          ))}
          <g className="frame-beam">
            <path d="M10 30h64" strokeWidth="7" opacity=".13" />
            <path d="M6 32h72" strokeWidth="2.4" />
          </g>
        </svg>
      </div>
    </section>
  );
}
