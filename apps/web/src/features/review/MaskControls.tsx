import { useState } from "react";
import { type Client, RequestError } from "../../api/client";
import { labelTracks } from "../search/TrackGroups";

export function maskFailure(e: unknown) {
  if (!(e instanceof RequestError))
    return "The API connection was interrupted. Check the local server.";
  switch (e.status) {
    case 401:
      return "The local session expired. Reload this page to reconnect.";
    case 403:
      return "Mask review is unavailable with the current permissions.";
    case 404:
      return "Masks require a reviewed, locally uploaded non-personal video with current processing, playback and search permissions.";
    case 409:
      return "The recording changed. Refresh to use the current version.";
    default:
      return "The API could not load masks (HTTP " + e.status + ").";
  }
}

export function RenameMask({
  api,
  video,
  run,
  refresh,
}: {
  api: Client;
  video: string;
  run: { id: string; revision: number; label: string };
  refresh: () => void;
}) {
  const [active, edit] = useState(false);
  const [label, name] = useState(run.label);
  const [busy, lock] = useState(false);
  const [error, fail] = useState("");
  if (!active)
    return (
      <button
        className="end"
        onClick={() => {
          edit(true);
          name(run.label);
          fail("");
        }}
      >
        Rename
      </button>
    );
  return (
    <form
      className="row mask-rename"
      onSubmit={async (e) => {
        e.preventDefault();
        if (!label.trim() || busy) return;
        lock(true);
        try {
          await labelTracks(api, video, "mask", [run], label.trim());
          edit(false);
          refresh();
        } catch (e) {
          fail(
            e instanceof RequestError && e.status === 409
              ? "This track changed. Refresh and try again."
              : "Could not save the mask name.",
          );
        } finally {
          lock(false);
        }
      }}
    >
      <input
        aria-label="Mask name"
        maxLength={64}
        autoFocus
        required
        value={label}
        onChange={(e) => name(e.target.value)}
      />
      <button disabled={busy || !label.trim()} className="primary">
        Save mask name
      </button>
      <button type="button" disabled={busy} onClick={() => edit(false)}>
        Cancel
      </button>
      {error && <p role="alert">{error}</p>}
    </form>
  );
}
