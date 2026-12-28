import type { Box } from "./useMaskFrame";
import "./trackBox.css";

type Props = {
  box: Box;
  label: string;
  draft?: boolean;
  hideName?: boolean;
  aspect?: number;
  color?: string;
};

// The editor already fits the picture. In the player, match object-fit: contain
// so the box excludes the letterboxing while the label stays in CSS pixels.
export function TrackBox({
  box,
  label,
  draft,
  aspect,
  hideName,
  color,
}: Props) {
  const [left, top, right, bottom] = box;
  const center = ((left + right) / 2) * 100;
  const below = top < 0.13 && bottom < 0.8;
  return (
    <div className="track-annotation" style={{ color }}>
      <div
        className="track-picture"
        style={
          aspect
            ? {
                width: `min(100%, ${100 * aspect}cqh)`,
                height: `min(100%, ${100 / aspect}cqw)`,
              }
            : undefined
        }
      >
        <div
          className={draft ? "track-box selection-rect" : "track-box"}
          data-testid="track-box"
          style={{
            left: left * 100 + "%",
            top: top * 100 + "%",
            width: (right - left) * 100 + "%",
            height: (bottom - top) * 100 + "%",
          }}
        />
        {!hideName && (
          <span
            className="track-name"
            data-testid="track-name"
            dir="auto"
            style={{
              backgroundColor: color,
              left: center + "%",
              transform: `translateX(-${center}%)`,
              top: below
                ? `min(${bottom * 100}%, 100% - var(--tag-height))`
                : `max(0px, ${top * 100}% - var(--tag-height))`,
            }}
          >
            {label.trim() || "Unnamed track"}
          </span>
        )}
      </div>
    </div>
  );
}

export function TrackBoxToggle({
  checked,
  onChange,
}: {
  checked: boolean;
  onChange: (show: boolean) => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      className="track-box-toggle"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
    >
      <span className="switch-track" aria-hidden="true" />
      Box &amp; name
    </button>
  );
}
