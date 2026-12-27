import { useState } from "react";
import { Download } from "lucide-react";
import { type Client, RequestError, post } from "../../api/client";
import { formatElapsed } from "./clock";

type Preview = {
  snapshot?: string;
  id: string;
  count: number;
  start_ms: number;
  end_ms: number;
  expires_at: string;
};
const formats = {
  srt: "SubRip (.srt)",
  vtt: "WebVTT (.vtt)",
  txt: "Time-coded text",
  csv: "Spreadsheet (.csv)",
  json: "Citations (.json)",
};

type Source = { api: Client; video: string };

export function TranscriptExport(props: Source) {
  return (
    <details className="panel card export-text">
      <summary>
        <Download size={17} /> Export transcript
      </summary>
      <p>
        Download the current corrected text for this recording. Gaps stay empty.
        No audio or video is included.
      </p>
      <ExportControls {...props} />
    </details>
  );
}

export function InsightsExport(props: Source & { snapshot: string }) {
  return (
    <div className="insight-export">
      <ExportControls {...props} />
    </div>
  );
}

function ExportControls({
  api,
  video,
  snapshot,
}: Source & { snapshot?: string }) {
  const insights = snapshot !== undefined;
  const [format, choose] = useState("srt");
  const [grant, preview] = useState<Preview>();
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  const [ready, done] = useState(false);
  const base = "/videos/" + video + "/exports";
  async function run() {
    wait(true);
    fail("");
    done(false);
    try {
      if (!grant) {
        const selection = await api<Preview>(
          base,
          post({ format: insights ? "insights" : format }),
        );
        if (insights && selection.snapshot !== snapshot)
          throw new RequestError(409);
        preview(selection);
        return;
      }
      const file = await api<{ content: string; filename: string }>(
        base + "/" + grant.id + "/download",
        post({ decision: "reviewed_local_nonpersonal" }),
      );
      const url = URL.createObjectURL(
        new Blob([file.content], { type: "application/octet-stream" }),
      );
      const a = document.createElement("a");
      a.href = url;
      a.download = file.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 30000);
      preview(undefined);
      done(true);
    } catch (e) {
      preview(undefined);
      fail(
        e instanceof RequestError && e.status === 413
          ? insights
            ? "This recording exceeds the limit for a full insights download."
            : "This transcript exceeds the local limit of 10,000 cues or 8 MiB."
          : e instanceof RequestError && e.status === 409
            ? insights
              ? "The report changed. Reopen Video insights and review the new report."
              : "The transcript changed. Review the updated selection."
            : "Export unavailable or expired. Check permissions and preview again.",
      );
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <div className="row">
        {insights ? (
          <small>
            JSON · Whole recording, including groups outside the current filter
          </small>
        ) : (
          <select
            aria-label="Transcript format"
            disabled={busy}
            value={format}
            onChange={(e) => {
              choose(e.target.value);
              preview(undefined);
              fail("");
              done(false);
            }}
          >
            {Object.entries(formats).map(([key, value]) => (
              <option key={key} value={key}>
                {value}
              </option>
            ))}
          </select>
        )}
        {!grant && (
          <button disabled={busy} onClick={run}>
            {insights ? (
              <>
                <Download size={16} />
                Preview insights export
              </>
            ) : (
              "Preview export"
            )}
          </button>
        )}
      </div>
      {grant && (
        <>
          <p>
            {grant.count}{" "}
            {insights
              ? grant.count === 1
                ? "observation"
                : "observations"
              : "cues"}{" "}
            · {formatElapsed(grant.start_ms)} – {formatElapsed(grant.end_ms)} ·
            Expires at {new Date(grant.expires_at).toLocaleTimeString()}
          </p>
          <p>
            {insights &&
              "Includes indexed text, track labels, identifiers, timestamps and topic excerpts. "}
            Confirm that you reviewed this non-personal{" "}
            {insights ? "report" : "transcript"} and approve a local copy.
            Downloaded files cannot be recalled.
          </p>
          <div className="row">
            <button disabled={busy} onClick={run} className="primary">
              Approve and download
            </button>
            <button disabled={busy} onClick={() => preview(undefined)}>
              Cancel
            </button>
          </div>
        </>
      )}
      {error && <p role="alert">{error}</p>}
      {ready && (
        <p role="status">Download started. The approval was used once.</p>
      )}
    </>
  );
}
