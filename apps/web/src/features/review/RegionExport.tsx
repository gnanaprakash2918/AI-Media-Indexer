import { useEffect, useState } from "react";
import { type Client, post, RequestError } from "../../api/client";
import { Download } from "lucide-react";

type Clip = { id: string; content: string; expires_at: string };
type Grant = {
  id: string;
  url: string;
  expires: number;
  region: Record<string, string | number>;
};

function clipURL(data: string) {
  const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
  return URL.createObjectURL(new Blob([bytes], { type: "video/mp4" }));
}

export function RegionExport({
  api,
  video,
  duration,
}: {
  api: Client;
  video: string;
  duration: number;
}) {
  const base = "/videos/" + video + "/regions";
  const [grant, setGrant] = useState<Grant>();
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  const [approved, approve] = useState(false);
  useEffect(() => {
    if (!grant) return;
    const timeout = window.setTimeout(
      () => {
        setGrant(undefined);
        fail("Preview expired. Render a fresh preview.");
      },
      Math.max(0, grant.expires - Date.now()),
    );
    return () => {
      clearTimeout(timeout);
      URL.revokeObjectURL(grant.url);
    };
  }, [grant]);
  const fields = [
    ["start_ms", "Start (ms)", 0, 0],
    ["end_ms", "End (ms)", 1, Math.min(1000, duration)],
    ["x", "Left (px)", 0, 10],
    ["y", "Top (px)", 0, 10],
    ["width", "Width (px)", 1, 64],
    ["height", "Height (px)", 1, 48],
  ] as const;
  return (
    <details className="panel card export-text">
      <summary>
        <Download size={17} /> Edit a silent clip
      </summary>
      <p>
        Use a reviewed, non-personal local video. Choose up to five seconds at
        frame boundaries and a fixed rectangle in displayed video pixels. Audio,
        subtitles and metadata are omitted. Review the entire clip before
        saving. Blur can leave details recognizable.
      </p>
      <form
        onSubmit={async (event) => {
          event.preventDefault();
          if (busy) return;
          const data = new FormData(event.currentTarget);
          wait(true);
          fail("");
          try {
            if (!grant) {
              const region: Record<string, string | number> = {
                operation: String(data.get("operation")),
              };
              for (const [key] of fields) region[key] = Number(data.get(key));
              const result = await api<Clip>(base, post(region));
              approve(false);
              setGrant({
                id: result.id,
                url: clipURL(result.content),
                expires: Date.parse(result.expires_at),
                region,
              });
            } else if (approved) {
              const file = await api<{ filename: string; content: string }>(
                base + "/" + grant.id + "/download",
                post({
                  decision: "reviewed_entire_silent_nonpersonal_clip",
                  region: grant.region,
                }),
              );
              const a = document.createElement("a");
              a.href = clipURL(file.content);
              a.download = file.filename;
              a.click();
              window.setTimeout(() => URL.revokeObjectURL(a.href), 30000);
              setGrant(undefined);
            }
          } catch (e) {
            setGrant(undefined);
            fail(
              e instanceof RequestError && e.status === 422
                ? "Check the frame boundaries, fixed frame rate, clip length and rectangle. Edge fill needs a margin on every side."
                : "Clip unavailable. Check local permissions and preview again.",
            );
          } finally {
            wait(false);
          }
        }}
      >
        <fieldset disabled={busy || !!grant} className="region-fields">
          <legend>Clip selection</legend>
          <label>
            Fill method
            <select name="operation">
              <option value="redact">Solid black</option>
              <option value="blur">Gaussian blur</option>
              <option value="inpaint">Interpolate from edges</option>
            </select>
          </label>
          {fields.map(([key, label, min, initial]) => (
            <label key={key}>
              {label}
              <input
                required
                name={key}
                type="number"
                min={min}
                max={key.endsWith("_ms") ? duration : undefined}
                defaultValue={initial}
              />
            </label>
          ))}
        </fieldset>
        {grant && (
          <>
            <video
              controls
              muted
              playsInline
              aria-label="Silent edit preview"
              src={grant.url}
              style={{ maxWidth: "100%" }}
            />
            <label className="row">
              <input
                type="checkbox"
                checked={approved}
                onChange={(e) => approve(e.target.checked)}
              />
              I reviewed the entire clip and have permission to export it.
            </label>
            <button
              type="button"
              disabled={busy}
              onClick={() => setGrant(undefined)}
            >
              Edit selection
            </button>
          </>
        )}
        <button disabled={busy || (!!grant && !approved)}>
          {grant ? "Download silent clip" : "Render preview"}
        </button>
        {error && <p role="alert">{error}</p>}
      </form>
    </details>
  );
}
