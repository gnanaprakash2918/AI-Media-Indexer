import { useState, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { post, type Client } from "../../api/client";
import {
  Captions,
  CheckCircle2,
  FileVideo,
  Settings2,
  ShieldCheck,
  UploadCloud,
} from "lucide-react";
import "./ingest.css";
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
  const locked = !!video || active;
  function choose(files: FileList | null) {
    if (!files?.length || locked) return;
    setError("");
    for (const file of Array.from(files)) {
      if (file.name.toLowerCase().endsWith(".mp4")) pick(file);
      else if (file.name.toLowerCase().endsWith(".srt")) attach(file);
      else setError("Select the generated MP4 and SRT files.");
    }
  }
  return (
    <section className="ingest">
      <h1>Ingest media</h1>
      <p>
        This local demo can index only the generated <code>lantern.mp4</code>{" "}
        and <code>lantern.srt</code> pair in <code>.local/fixtures</code>.
      </p>
      <div
        className="ingest-form"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          choose(e.dataTransfer.files);
        }}
      >
        <section className="panel card">
          <h2>
            <FileVideo size={19} />
            Media file
          </h2>
          <label className={"file-field" + (media ? " attached" : "")}>
            {media ? <CheckCircle2 size={27} /> : <UploadCloud size={30} />}
            <b>{media?.name ?? "Browse or drop an MP4 here"}</b>
            <small>
              {media
                ? media.size.toLocaleString() + " bytes"
                : "You can drop both files together."}
            </small>
            <input
              disabled={locked}
              type="file"
              aria-label="Media file"
              accept=".mp4"
              onChange={(e) => choose(e.target.files)}
            />
          </label>
          <h2>
            <Captions size={19} />
            Subtitle file
          </h2>
          <label className={"file-field" + (subtitle ? " attached" : "")}>
            {subtitle ? <CheckCircle2 size={27} /> : <Captions size={28} />}
            <b>{subtitle?.name ?? "Browse or drop an SRT here"}</b>
            <small>
              {media
                ? "For " + media.name
                : "Timestamps link each line to the video."}
            </small>
            <input
              aria-label="Subtitle file"
              disabled={locked}
              type="file"
              accept=".srt"
              onChange={(e) => choose(e.target.files)}
            />
          </label>
        </section>
        <section className="panel card">
          <h2>
            <Settings2 size={19} />
            Indexing profile
          </h2>
          <p>Search supplied subtitles. The demo skips speech recognition.</p>
          <label>
            Source language
            <select
              disabled={locked}
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              <option value="und">Unspecified</option>
              <option value="en">English</option>
              <option value="ta">தமிழ்</option>
              <option value="ar">العربية</option>
            </select>
          </label>
          <hr />
          <h2>
            <ShieldCheck size={19} />
            Permissions
          </h2>
          <p>
            Files stay restricted until a reviewer approves the synthetic
            recording.
          </p>
          {size > 0 && (
            <>
              <progress
                aria-label="Uploaded bytes"
                value={progress}
                max={size}
              />
              <small className="bytes">
                {progress.toLocaleString()} of {size.toLocaleString()} bytes
                transferred
              </small>
            </>
          )}
          <div className="row actions">
            {!video && (
              <>
                <button
                  disabled={active || !media?.size || !subtitle?.size}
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
      </div>
    </section>
  );
}
