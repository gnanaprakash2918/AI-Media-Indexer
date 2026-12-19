import { useState, useRef, useEffect } from "react";
import { DeleteRecording } from "../library/DeleteRecording";
import { Link, useNavigate } from "react-router-dom";
import { post, RequestError, type Client } from "../../api/client";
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
const enrichments = {
  scene: "Detect scenes",
  ocr: "Read on-screen text",
  face: "Track face appearances",
  voice: "Separate voices",
};
interface Props {
  api: Client;
  root: string;
  reviewer: boolean;
  user: string;
}

export function ImportWizard({ api, root, reviewer, user }: Props) {
  const [access, setAccess] = useState<{
    local_import: boolean;
    speech: boolean;
    local_retrieval: boolean;
    channels?: string[];
  }>();
  const [pending, setPending] = useState<
    { id: string; title: string; job_id?: string }[]
  >([]);
  const picker = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    api<{ local_import: boolean; speech: boolean; local_retrieval: boolean }>(
      "/capabilities",
      { signal: controller.signal },
    )
      .then(setAccess)
      .catch(() => {
        if (!controller.signal.aborted)
          setError("Unable to check local indexing. Reload to retry.");
      });
    return () => controller.abort();
  }, [api]);
  const [media, pick] = useState<File>();
  const [subtitle, attach] = useState<File>();
  const [language, setLanguage] = useState("und");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [active, setActive] = useState(false);
  const [video, setVideo] = useState("");
  const [selection, chooseAnalysis] = useState<{
    video: string;
    items: string[];
  }>({ video: "", items: [] });
  const selected = selection.video === video ? selection.items : [];
  const available = Object.entries(enrichments).filter(
    ([kind]) =>
      access?.channels?.includes(kind) &&
      (kind === "voice" || !media?.type.startsWith("audio/")),
  );
  useEffect(() => {
    if (!access?.local_import || !reviewer || video) return;
    const ac = new AbortController();
    api<{ items: typeof pending }>("/intake", { signal: ac.signal })
      .then((r) => setPending(r.items))
      .catch(() => {
        if (!ac.signal.aborted) setPending([]);
      });
    return () => ac.abort();
  }, [access, api, reviewer, video]);
  const [progress, setProgress] = useState(0);
  const paused = useRef(false);
  const navigate = useNavigate();
  const key = "pending/" + user + root;
  async function start() {
    if (!media) {
      picker.current?.click();
      return;
    }
    if (!media.size || subtitle?.size === 0) {
      setError("Empty files cannot be uploaded.");
      return;
    }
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
      const sidecars: string[] = [];
      if (subtitle) {
        const text = await transfer(subtitle, "subtitle", movie.id);
        await api(
          "/uploads/" + text.id + "/complete",
          post({ digests: text.digests }),
        );
        sidecars.push(text.id);
      }
      setStatus("Checking the recording");
      const result = await api<{ video_id: string }>(
        "/uploads/" + movie.id + "/complete",
        post({ digests: movie.digests, sidecar_ids: sidecars }),
      );
      setVideo(result.video_id);
      sessionStorage.removeItem(key + "media");
      sessionStorage.removeItem(key + "subtitle");
      setStatus("Upload complete. Approve this recording to begin indexing.");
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
  async function approve(id: string) {
    setError("");
    setStatus("Preparing the indexing job");
    setActive(true);
    try {
      const result = await api<{ job_id: string }>(
        "/videos/" + id + "/review",
        post({
          decision: "reviewed_local_nonpersonal",
          expected_revision: 0,
          ...(id === video && selected.length ? { analyses: selected } : {}),
        }),
      );
      navigate(root + "/jobs/" + result.job_id);
    } catch (e) {
      setStatus("Upload restricted");
      setError(
        e instanceof RequestError && e.status === 503
          ? selected.length
            ? "A local model is unavailable. Check Settings and review the selected analyses."
            : "Whisper is unavailable. Start again with an SRT file."
          : e instanceof RequestError && e.status === 422
            ? selected.length
              ? "Check the file or deselect options that need a missing stream. Voice separation requires an audio track."
              : "This recording could not be decoded. Check its format and duration."
            : "Could not start indexing. Retry or check Jobs.",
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
      if (/\.(mp4|m4v|mov|mkv|webm|mp3|m4a|wav)$/i.test(file.name)) pick(file);
      else if (file.name.toLowerCase().endsWith(".srt")) attach(file);
      else
        setError("Choose a supported audio or video file and an optional SRT.");
    }
  }
  return (
    <section className="ingest">
      <h1>Ingest media</h1>
      <p>
        Add a recording to your library. Uploads and indexing stay on this
        computer.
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
            <b>{media?.name ?? "Choose or drop a recording"}</b>
            <small>
              {media
                ? media.size.toLocaleString() + " bytes"
                : "MP4, MOV, M4V, MKV, WebM, MP3, M4A or WAV"}
            </small>
            <input
              disabled={locked}
              type="file"
              ref={picker}
              aria-label="Media file"
              accept=".mp4,.m4v,.mov,.mkv,.webm,.mp3,.m4a,.wav"
              onChange={(e) => choose(e.target.files)}
            />
          </label>
          <h2>
            <Captions size={19} />
            Subtitles · Optional
          </h2>
          <label className={"file-field" + (subtitle ? " attached" : "")}>
            {subtitle ? <CheckCircle2 size={27} /> : <Captions size={28} />}
            <b>{subtitle?.name ?? "Choose or drop an SRT file"}</b>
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
          {subtitle && (
            <button
              disabled={locked}
              onClick={() => {
                attach(undefined);
              }}
            >
              Remove subtitles
            </button>
          )}
        </section>
        <section className="panel card">
          <h2>
            <Settings2 size={19} />
            Local indexing
          </h2>
          <p>
            {subtitle
              ? "Index the supplied subtitles and preserve the original audio."
              : access?.speech
                ? "Whisper large-v3-turbo transcribes speech automatically."
                : "For recordings with audio, attach an SRT. Local speech recognition is unavailable."}
          </p>
          {access && (
            <p>
              {access.local_retrieval
                ? "SigLIP 2 indexes video even without speech or subtitles. It samples each second and adds frames at visual changes."
                : "Visual indexing is unavailable. Video frames will not be searchable."}
            </p>
          )}
          <label>
            Source language
            <select
              disabled={locked}
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              <option value="und">Detect automatically</option>
              <option value="en">English</option>
              <option value="hi">Hindi</option>
              <option value="te">Telugu</option>
              <option value="kn">Kannada</option>
              <option value="ml">Malayalam</option>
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
            {video
              ? "By choosing Approve and index, you confirm you reviewed the full recording and any subtitles, they contain no personal data, and you authorize local indexing, search and playback."
              : "Upload one recording, then review it before indexing. No separate sign-in is needed."}
          </p>
          {video &&
            reviewer &&
            access?.local_import &&
            available.length > 0 && (
              <fieldset className="additional-analysis" disabled={active}>
                <legend>Optional analysis</legend>
                <small>
                  Approve each task for this non-personal recording only.
                  Selected tasks start after indexing and appear in Jobs.
                </small>
                {available.map(([kind, label]) => (
                  <label key={kind}>
                    <input
                      type="checkbox"
                      checked={selected.includes(kind)}
                      onChange={(event) => {
                        chooseAnalysis({
                          video,
                          items: event.target.checked
                            ? [...selected, kind]
                            : selected.filter((item) => item !== kind),
                        });
                      }}
                    />
                    {label}
                  </label>
                ))}
                <small>
                  Face and voice numbers stay separate. They do not identify
                  people.
                </small>
              </fieldset>
            )}
          {access && (!access.local_import || !reviewer) && (
            <p role="alert">Local ingestion requires the local owner.</p>
          )}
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
                <button disabled={active} className="primary" onClick={start}>
                  {media ? "Start upload" : "Choose recording"}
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
                  sessionStorage.getItem(key + "media") && (
                    <button onClick={cancel}>Cancel transfer</button>
                  )
                )}
              </>
            )}
            {video && reviewer && access?.local_import && (
              <>
                <button
                  className="primary"
                  onClick={() => approve(video)}
                  disabled={active}
                >
                  Approve and index
                </button>
                <button
                  disabled={active}
                  onClick={() => {
                    setVideo("");
                    setStatus("");
                    setError("");
                    setProgress(0);
                  }}
                >
                  Start again
                </button>
              </>
            )}
          </div>
          {video && (
            <DeleteRecording
              api={api}
              recording={{
                id: video,
                title:
                  media?.name ??
                  pending.find((r) => r.id === video)?.title ??
                  "recording",
              }}
              done={() => {
                setVideo("");
                setStatus("Upload deleted");
                setError("");
                setProgress(0);
              }}
            />
          )}
          <span role="status">{status}</span>
          {error && <p role="alert">{error}</p>}
        </section>
      </div>
      {!video && pending.length > 0 && (
        <section className="panel card" style={{ marginTop: 20 }}>
          <h2>Unfinished imports</h2>
          {pending.map((row) => (
            <div className="row job-entry" key={row.id}>
              <strong>{row.title}</strong>
              {row.job_id ? (
                <Link className="accent end" to={root + "/jobs/" + row.job_id}>
                  View job
                </Link>
              ) : (
                <button
                  className="end"
                  disabled={active}
                  onClick={() => {
                    setVideo(row.id);
                    pick(undefined);
                    attach(undefined);
                    setStatus("Review " + row.title + " before indexing.");
                  }}
                >
                  Review upload
                </button>
              )}
              <DeleteRecording
                api={api}
                recording={row}
                done={() => setPending((p) => p.filter((r) => r.id !== row.id))}
              />
            </div>
          ))}
        </section>
      )}
    </section>
  );
}
