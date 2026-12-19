import { useState, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { post, type Client } from "../../api/client";
interface Transfer {
  id: string;
  received_parts: Record<string, string>;
  part_bytes: number;
  size_bytes: string;
  state: string;
}
interface Props {
  api: Client;
  root: string;
  reviewer: boolean;
  user: string;
}

export function ImportWizard({ api, root, reviewer, user }: Props) {
  const [media, pick] = useState<File>();
  const [subtitle, attach] = useState<File>();
  const [language, setLanguage] = useState("und");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [active, setActive] = useState(false);
  const [video, setVideo] = useState("");
  const [progress, setProgress] = useState(0);
  const paused = useRef(false);
  const navigate = useNavigate();
  const key = "pending/" + user + root;
  async function start() {
    if (!media || !subtitle) return;
    setActive(true);
    setError("");
    paused.current = false;
    let count = 0;
    async function transfer(file: File, kind: string, parent?: string) {
      const saved = sessionStorage.getItem(key + kind);
      const row = saved
        ? await api<Transfer>("/uploads/" + saved)
        : await api<Transfer>(
            "/uploads",
            post({
              display_name: file.name,
              size_bytes: file.size,
              media_kind: kind,
              source_binding: parent,
              language,
            }),
          );
      sessionStorage.setItem(key + kind, row.id);
      const digests: string[] = [];
      if (Number(row.size_bytes) !== file.size)
        throw Error("Reselect the original files or cancel the transfer.");
      for (let offset = 0; offset < file.size; offset += row.part_bytes) {
        if (paused.current)
          throw Error("Transfer paused. Reselect the same files to resume.");
        const part = file.slice(offset, offset + row.part_bytes);
        const hash = await crypto.subtle.digest(
          "SHA-256",
          await part.arrayBuffer(),
        );
        const digest = Array.from(new Uint8Array(hash), (b) =>
          b.toString(16).padStart(2, "0"),
        ).join("");
        const n = digests.length;
        const previous = row.received_parts[n];
        if (previous && previous !== digest)
          throw Error(
            "File contents changed. Cancel this transfer to start again.",
          );
        if (!previous)
          await api("/uploads/" + row.id + "/parts/" + n, {
            method: "PUT",
            body: part,
            headers: {
              Digest: digest,
              "Content-Range":
                "bytes " +
                offset +
                "-" +
                (offset + part.size - 1) +
                "/" +
                file.size,
            },
          });
        digests.push(digest);
        count += part.size;
        setProgress(count);
      }
      return { id: row.id, digests };
    }
    try {
      setStatus("Transferring media");
      const movie = await transfer(media, "media");
      const text = await transfer(subtitle, "subtitle", movie.id);
      await api(
        "/uploads/" + text.id + "/complete",
        post({ digests: text.digests }),
      );
      const result = await api<{ video_id: string }>(
        "/uploads/" + movie.id + "/complete",
        post({ digests: movie.digests, sidecar_ids: [text.id] }),
      );
      setVideo(result.video_id);
      sessionStorage.removeItem(key + "media");
      sessionStorage.removeItem(key + "subtitle");
      setStatus("Restricted · Awaiting intake review");
    } catch (e) {
      setError((e as Error).message);
      setStatus("Transfer interrupted");
    } finally {
      setActive(false);
    }
  }
  async function cancel() {
    const id = sessionStorage.getItem(key + "media");
    try {
      if (id) await api("/uploads/" + id, { method: "DELETE" });
      sessionStorage.removeItem(key + "media");
      sessionStorage.removeItem(key + "subtitle");
      setStatus("Transfer cancelled");
      setProgress(0);
      setError("");
    } catch (e) {
      setError((e as Error).message);
    }
  }
  async function approve() {
    setActive(true);
    try {
      const result = await api<{ job_id: string }>(
        "/videos/" + video + "/review",
        post({
          decision: "reviewed_synthetic_nonpersonal",
          expected_revision: 0,
        }),
      );
      navigate(root + "/jobs/" + result.job_id);
    } catch {
      setError(
        "Approval unavailable. Only the locally generated fixture pair is eligible.",
      );
    } finally {
      setActive(false);
    }
  }
  const size = (media?.size ?? 0) + (subtitle?.size ?? 0);
  return (
    <>
      <h1>Import recording</h1>
      <section
        className="panel card stack"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          if (!active && !video) pick(e.dataTransfer.files[0]);
        }}
      >
        <h2>Choose media</h2>
        <p>
          Drop the generated MP4 here and attach its SRT. Files stay restricted
          until review.
        </p>
        <label>
          Media file
          <input
            disabled={!!video || active}
            type="file"
            accept="video/*,audio/*"
            onChange={(e) => pick(e.target.files?.[0])}
          />
        </label>
        <h2>Attach timed text</h2>
        <label>
          Subtitle file
          <input
            disabled={!!video || active}
            type="file"
            accept=".srt"
            onChange={(e) => attach(e.target.files?.[0])}
          />
        </label>
        <h2>Indexing profile</h2>
        <p>
          Fixture · Supplied text only. Language recognition is unavailable.
        </p>
        <label>
          Source language
          <input
            disabled={!!video || active}
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
          />
        </label>
        <h2>Permissions</h2>
        <p>
          Reviewers can approve the locally generated synthetic clip after
          upload.
        </p>
        {size > 0 && (
          <>
            <progress aria-label="Uploaded bytes" value={progress} max={size} />
            <small>
              {media?.name} · {progress} of {size} bytes · At least {size} bytes
              of storage
            </small>
          </>
        )}
        <div className="row">
          {!video && (
            <>
              <button
                disabled={active || !media || !subtitle}
                className="primary"
                onClick={start}
              >
                Start upload
              </button>
              {active ? (
                <button
                  onClick={() => {
                    paused.current = true;
                  }}
                >
                  Pause
                </button>
              ) : (
                <button onClick={cancel}>Cancel transfer</button>
              )}
            </>
          )}
          {video && reviewer && (
            <button className="primary" onClick={approve} disabled={active}>
              Approve synthetic fixture
            </button>
          )}
        </div>
        <span role="status">{status}</span>
        {error && <p role="alert">{error}</p>}
      </section>
    </>
  );
}
