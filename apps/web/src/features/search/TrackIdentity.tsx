import { createContext, useContext, useState } from "react";
import { Copy, Fingerprint, Search, ChevronDown } from "lucide-react";
import { useViewState } from "../../app/ViewHistory";
import "./identity.css";

export const OpenTrackSearch = createContext<
  (query: string, video: string) => void
>(() => {});

export function TrackIdentity({
  kind,
  id,
  group,
  original,
  video,
  fragment,
}: {
  kind: string;
  id?: string;
  group?: string;
  original?: string;
  video: string;
  fragment?: string;
}) {
  const search = useContext(OpenTrackSearch);
  const [message, report] = useState("");
  const [open, expand] = useViewState(
    "track.identity." + video + "." + (fragment ?? id),
    false,
  );
  if (!id || (kind !== "face" && kind !== "voice")) return null;
  const name = kind === "face" ? "Face" : "Voice";
  const number = original?.match(/^(?:Face|Voice) (\d+)$/i)?.[1];
  async function copy(value: string) {
    try {
      await navigator.clipboard.writeText(value);
      report("Copied");
    } catch {
      report("Select the ID above to copy it manually.");
    }
  }
  const groupQuery = group && group !== id ? name + " group ID " + group : "";
  return (
    <details className="track-identity" open={open}>
      <summary
        onClick={(event) => {
          event.preventDefault();
          report("");
          expand(!open);
        }}
      >
        <Fingerprint size={15} aria-hidden="true" />
        {name} ID{number ? " " + number : ""} <span>{id.slice(0, 8)}…</span>
        <ChevronDown size={14} aria-hidden="true" />
      </summary>
      <div>
        <small>Track ID · This recording</small>
        <code dir="ltr">{id}</code>
        <div className="row">
          <button
            type="button"
            onClick={() => search(name + " ID " + id, video)}
          >
            <Search size={14} />
            Find clips
          </button>
          <button type="button" onClick={() => copy(id)}>
            <Copy size={14} />
            Copy ID
          </button>
        </div>
        {groupQuery && (
          <>
            <small>Saved group ID</small>
            <code dir="ltr">{group}</code>
            <div className="row">
              <button type="button" onClick={() => search(groupQuery, video)}>
                Find group clips
              </button>
              <button type="button" onClick={() => copy(groupQuery)}>
                Copy group search
              </button>
            </div>
          </>
        )}
        {message && <small role="status">{message}</small>}
      </div>
    </details>
  );
}
