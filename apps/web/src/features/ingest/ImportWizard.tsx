import { useViewState } from "../../app/ViewHistory";
import { useState, useRef, useEffect } from "react";
import { DeleteRecording } from "../library/DeleteRecording";
import { Recordings } from "../library/Home";
import { Recovery, type Recoverable } from "../jobs/Recovery";
import { Link, useNavigate } from "react-router-dom";
import { post, RequestError, type Client } from "../../api/client";
import SubtitleIcon from "@hugeicons/core-free-icons/SubtitleIcon";
import { Checkmark } from "../../app/Checkmark";
import FileVideoIcon from "@hugeicons/core-free-icons/FileVideoIcon";
import Link01Icon from "@hugeicons/core-free-icons/Link01Icon";
import Layers01Icon from "@hugeicons/core-free-icons/Layers01Icon";
import Setting06Icon from "@hugeicons/core-free-icons/Setting06Icon";
import ShieldCheckIcon from "@hugeicons/core-free-icons/ShieldCheckIcon";
import { Icon } from "../../app/Icon";
import { MediaFan } from "../library/MediaFan";
import {
  checkResumeStorage,
  readTransfer,
  volatileTransfers,
  clearTransfer,
  hasTransfer,
  transferRecording,
  TransferPaused,
} from "./transfer";
import "./ingest.css";
import { pairFiles, type Pair } from "./files";
import { downloadVideo, type ImportedVideo } from "./link";
import { VideoLinkInput } from "./VideoLinkInput";
import { CaptionPreview, useCaptionPreview } from "./CaptionPreview";
import { languageName } from "../review/language";

type Entry = Pair & {
  id: string;
  video?: string;
  job?: string;
  message?: string;
  error?: string;
};
const enrichments = {
  scene: "Detect scenes",
  object: "Detect and track objects",
  sound: "Recognize sound events",
  ocr: "Read on-screen text",
  face: "Track face appearances",
  voice: "Separate voices",
};
interface Props {
  api: Client;
  root: string;
  reviewer: boolean;
  snapshot: number;
  canRead: boolean;
  user: string;
}

interface Capabilities {
  local_import: boolean;
  link_import?: boolean;
  speech: boolean;
  local_retrieval: boolean;
  channels?: string[];
}

export function ImportWizard({
  api,
  root,
  reviewer,
  user,
  snapshot,
  canRead,
}: Props) {
  const [access, setAccess] = useState<Capabilities>();
  const library = useRef<HTMLElement>(null);
  const unfinished = useRef<HTMLElement>(null);
  const [libraryCount, setLibraryCount] = useState<number>();
  const [pending, setPending] = useState<
    {
      id: string;
      title: string;
      job_id?: string;
      resumable?: Recoverable[];
      has_captions?: boolean;
    }[]
  >([]);
  const [pendingFailed, setPendingFailed] = useState(false);
  function showList(section: HTMLElement | null) {
    section?.focus({ preventScroll: true });
    section?.scrollIntoView({ block: "start" });
  }
  const [retryPending, refreshPending] = useState(0);
  const picker = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const controller = new AbortController();
    api<Capabilities>("/capabilities", { signal: controller.signal })
      .then(setAccess)
      .catch(() => {
        if (!controller.signal.aborted)
          setError("Unable to check local indexing. Reload to retry.");
      });
    return () => controller.abort();
  }, [api]);
  const [media, pick] = useState<File>();
  const [linkMode, setLinkMode] = useState(false);
  const [address, setAddress] = useState("");
  const [downloaded, setDownloaded] = useState<ImportedVideo>();
  const download = useRef<AbortController | null>(null);
  const linkKey = useRef("");
  const [batch, queue] = useState<Entry[]>([]);
  const [approved, review] = useState(false);
  const [customBatch, analyses] = useViewState<string[] | undefined>(
    "ImportWizard.customBatch",
    undefined,
  );
  const folder = useRef<HTMLInputElement>(null);
  const [subtitle, attach] = useState<File>();
  const [language, setLanguage] = useViewState("ImportWizard.language", "und");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [active, setActive] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [video, setVideo] = useState("");
  const previewId =
    video &&
    (downloaded?.subtitle_source ||
      (!linkMode && subtitle) ||
      pending.find((row) => row.id === video)?.has_captions)
      ? video
      : "";
  const preview = useCaptionPreview(api, previewId);
  const [selection, chooseAnalysis] = useViewState<{
    video: string;
    items: string[];
  }>("ImportWizard.selection", { video: "", items: [] });
  const installed = Object.keys(enrichments).filter((kind) =>
    access?.channels?.includes(kind),
  );
  const extra = customBatch ?? installed;
  const available = installed.filter(
    (kind) =>
      kind === "voice" || kind === "sound" || !media?.type.startsWith("audio/"),
  );
  const selected = selection.video === video ? selection.items : available;
  useEffect(() => {
    if (!access?.local_import || !reviewer || video) return;
    const ac = new AbortController();
    api<{ items: typeof pending }>("/intake", { signal: ac.signal })
      .then((r) => {
        if (ac.signal.aborted) return;
        setPendingFailed(false);
        setPending(r.items);
      })
      .catch(() => {
        if (!ac.signal.aborted) setPendingFailed(true);
      });
    return () => ac.abort();
  }, [access, api, reviewer, video, snapshot, retryPending]);
  const [progress, setProgress] = useState(0);
  const paused = useRef(false);
  useEffect(() => {
    // Reuse the key for a lost reply without persisting the link in browser storage.
    linkKey.current = crypto.randomUUID();
  }, [address, subtitle, language]);
  useEffect(() => {
    return () => {
      paused.current = true;
      download.current?.abort();
    };
  }, []);
  const navigate = useNavigate();
  const key = "pending/" + user + root;
  const [canResume] = useState(checkResumeStorage);
  useEffect(() => {
    if (!hasTransfer(key)) return;
    const prior = readTransfer(key + "language");
    if (prior) setLanguage(prior);
    const saved = readTransfer(key + "media");
    if (!saved) return;
    const controller = new AbortController();
    api<{ language: string }>("/uploads/" + saved, {
      signal: controller.signal,
    })
      .then((row) => {
        if (
          !controller.signal.aborted &&
          row.language &&
          readTransfer(key + "media") === saved
        )
          setLanguage(row.language);
      })
      .catch(() => {
        if (!controller.signal.aborted && readTransfer(key + "media") === saved)
          setError(
            "Could not check the saved upload. Retry or cancel this transfer.",
          );
      });
    return () => controller.abort();
  }, [key, api]);
  function switchSource(link: boolean) {
    if (link === linkMode) return;
    setLinkMode(link);
    pick(undefined);
    attach(undefined);
    setAddress("");
    setStatus("");
    setError("");
    setProgress(0);
  }
  async function startDownload() {
    if (active || video || !address.trim() || !access?.link_import || !reviewer)
      return;
    const controller = new AbortController();
    download.current = controller;
    setError("");
    setActive(true);
    setStatus("Downloading the video. Keep this page open.");
    try {
      const result = await downloadVideo(
        api,
        address,
        language,
        subtitle,
        linkKey.current,
        controller.signal,
      );
      setDownloaded(result);
      setAddress("");
      setVideo(result.video_id);
      setStatus("Download complete. Approve this recording to begin indexing.");
    } catch (e) {
      setStatus(controller.signal.aborted ? "Download cancelled" : "");
      if (!controller.signal.aborted) setError((e as Error).message);
    } finally {
      download.current = null;
      setActive(false);
    }
  }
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
    setProgress(0);
    paused.current = false;
    try {
      setVideo(
        await transferRecording(
          api,
          media,
          subtitle,
          language,
          key,
          paused,
          setProgress,
          setStatus,
        ),
      );
      setStatus("Upload complete. Approve this recording to begin indexing.");
    } catch (e) {
      if (e instanceof TransferPaused) {
        setStatus("Transfer paused. Resume with the same files.");
        setError("");
      } else {
        setError((e as Error).message);
        setStatus("Transfer interrupted");
      }
    } finally {
      setActive(false);
    }
  }
  async function cancel() {
    const id = readTransfer(key + "media");
    setCancelling(true);
    setActive(true);
    try {
      if (id) {
        try {
          await api("/uploads/" + id, { method: "DELETE" });
        } catch (e) {
          if (!(e instanceof RequestError && e.status === 404)) throw e;
        }
      }
      clearTransfer(key);
      setStatus("Transfer cancelled");
      setProgress(0);
      setError("");
    } catch (e) {
      setError(
        e instanceof RequestError && e.status === 409
          ? "The upload is already complete. Resume with the same files to review it."
          : "Unable to cancel. Check the API and retry.",
      );
    } finally {
      setCancelling(false);
      setActive(false);
    }
  }
  async function approve(id: string) {
    setError("");
    setStatus("Preparing the indexing job");
    setActive(true);
    try {
      const result = await api<{ job_id: string }>(
        "/videos/" + id + "/review",
        // Each new upload has one initial approval, even after a lost response.
        post(
          {
            decision: "reviewed_local_nonpersonal",
            expected_revision: 0,
            analyses: selected,
            adapt_to_streams: true,
            ...(previewId && { use_whisper: preview.whisper }),
          },
          id,
        ),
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
  const uploading = active && !cancelling && !video && !linkMode && size > 0;
  const locked = !!video || active;
  const reopened = video && pending.find((row) => row.id === video);
  function transcriptPlan() {
    if (previewId) {
      if (!preview.sample)
        return "Review the caption sample before choosing a transcript.";
      if (!preview.whisper)
        return "Search will use these captions and skip Whisper.";
      return access?.speech
        ? "Whisper will transcribe the audio for search. You can view both tracks in the player."
        : "Local speech recognition is unavailable.";
    }
    if (subtitle)
      return "Index the supplied subtitles and preserve the original audio.";
    if (linkMode && !downloaded) {
      const plan =
        language === "und"
          ? "Use the audio language or an unambiguous caption language to find subtitles."
          : "Look for " + languageName(language) + " subtitles.";
      return plan + " Preview available captions before indexing.";
    }
    return access?.speech
      ? "Whisper transcribes speech automatically."
      : "For recordings with audio, attach an SRT. Local speech recognition is unavailable.";
  }
  function change(id: string, patch: Partial<Entry>) {
    queue((current) =>
      current.map((entry) =>
        entry.id === id ? { ...entry, ...patch } : entry,
      ),
    );
  }
  async function runBatch() {
    if (active || !approved) return;
    setActive(true);
    paused.current = false;
    try {
      for (const entry of batch) {
        if (paused.current) break;
        if (entry.job || entry.ambiguous) continue;
        change(entry.id, { message: "Preparing upload", error: undefined });
        const size = entry.media.size + (entry.subtitle?.size ?? 0);
        try {
          if (!entry.media.size || entry.subtitle?.size === 0)
            throw Error("Empty file");
          const videoId =
            entry.video ??
            (await transferRecording(
              api,
              entry.media,
              entry.subtitle,
              language,
              key + "/batch/" + entry.id + "/",
              paused,
              (n) =>
                change(entry.id, {
                  message: "Uploading " + Math.floor((100 * n) / size) + "%",
                }),
              (message) => change(entry.id, { message }),
            ));
          change(entry.id, { video: videoId, message: "Waiting for approval" });
          if (paused.current) break;
          const job = await api<{ job_id: string }>(
            "/videos/" + videoId + "/review",
            post(
              {
                decision: "reviewed_local_nonpersonal",
                expected_revision: 0,
                analyses: extra,
                adapt_to_streams: true,
              },
              videoId,
            ),
          );
          change(entry.id, { job: job.job_id, message: "Queued" });
        } catch (e) {
          change(entry.id, {
            message: paused.current ? "Paused" : "Needs attention",
            error: paused.current ? undefined : (e as Error).message,
          });
        }
      }
    } finally {
      setActive(false);
    }
  }
  function choose(files: FileList | null, fromFolder = false) {
    if (!files?.length || locked) return;
    setError("");
    if (linkMode) {
      if (files.length === 1 && /\.srt$/i.test(files[0].name)) attach(files[0]);
      else
        setError(
          "Drop an SRT file here or choose Files to upload a recording.",
        );
      return;
    }
    const pairs = pairFiles(Array.from(files));
    if (fromFolder || pairs.length > 1 || files.length > 2) {
      if (!pairs.length) {
        setError("No supported recordings found.");
        return;
      }
      if (hasTransfer(key)) {
        setError("Resume or cancel the current upload first.");
        return;
      }
      review(false);
      analyses(undefined);
      queue(pairs.map((row) => ({ ...row, id: crypto.randomUUID() })));
      return;
    }
    if (hasTransfer(key))
      setStatus("Reselect the original files, then choose Resume upload.");
    for (const file of Array.from(files)) {
      if (/\.(mp4|m4v|mov|mkv|webm|mp3|m4a|wav)$/i.test(file.name)) pick(file);
      else if (file.name.toLowerCase().endsWith(".srt")) attach(file);
      else
        setError("Choose a supported audio or video file and an optional SRT.");
    }
  }
  if (batch.length) {
    const ready = batch.filter((row) => !row.ambiguous && !row.job);
    return (
      <section className="ingest">
        <h1>Import recordings</h1>
        <p>
          {batch.length} recordings ·{" "}
          {batch.filter((row) => row.subtitle).length} paired SRT files ·{" "}
          {batch.filter((row) => row.job).length} indexing jobs
        </p>
        <section className="panel card batch-list">
          <h2>Review queue</h2>
          <small>
            Only supported recordings and SRT files with the same folder and
            name are included. Ambiguous pairs are skipped.
          </small>
          {batch.map((row) => (
            <article className="row batch-item" key={row.id}>
              <div>
                <strong dir="auto">
                  {row.media.webkitRelativePath || row.media.name}
                </strong>
                <small>
                  {row.subtitle?.name ??
                    (row.ambiguous
                      ? "Multiple possible matches. Import separately."
                      : "No subtitles attached")}
                </small>
                {row.error && <small role="alert">{row.error}</small>}
              </div>
              <span className="end">{row.message}</span>
              {row.job ? (
                <Link to={root + "/jobs/" + row.job}>View job</Link>
              ) : (
                !row.video &&
                !row.message && (
                  <button
                    disabled={active}
                    onClick={() => {
                      review(false);
                      queue(batch.filter((x) => x !== row));
                    }}
                  >
                    Remove
                  </button>
                )
              )}
            </article>
          ))}
        </section>
        {ready.length > 0 && (
          <section className="panel card batch-options">
            <h2>Local indexing</h2>
            <p>
              Index available frames and captions. Each selected analysis runs
              on recordings that contain its stream.
            </p>
            <AnalysisOptions
              available={installed}
              disabled={active}
              selected={extra}
              change={(items) => {
                review(false);
                analyses(items);
              }}
            />
            <label>
              <input
                type="checkbox"
                disabled={active}
                checked={approved}
                onChange={(e) => review(e.target.checked)}
              />
              I reviewed all selected recordings and subtitles. They contain no
              personal data. I approve local indexing, search, playback and the
              selected analyses.
            </label>
            <div className="row">
              {active ? (
                <button
                  onClick={() => {
                    paused.current = true;
                  }}
                >
                  Pause batch
                </button>
              ) : (
                <button
                  className="primary"
                  disabled={!approved || !reviewer || !access?.local_import}
                  onClick={runBatch}
                >
                  {ready.some((row) => row.message)
                    ? "Resume batch"
                    : "Upload and index " + ready.length + " recordings"}
                </button>
              )}
              {active && (
                <small role="status">
                  Keep this page open during the transfer.
                </small>
              )}
            </div>
          </section>
        )}
        <div className="row">
          <button
            disabled={active}
            onClick={() => {
              queue([]);
              review(false);
              pick(undefined);
              attach(undefined);
            }}
          >
            Back to ingest
          </button>
          <Link to={root + "/jobs"}>All jobs</Link>
        </div>
      </section>
    );
  }
  return (
    <section className="ingest">
      <div className="row ingest-heading">
        <h1>Ingest media</h1>
        {(!canResume || volatileTransfers()) && (
          <p role="status">
            Keep this tab open to resume. Browser storage is unavailable, so
            reloading may lose transfer progress.
          </p>
        )}
        {canRead && (
          <button
            className="end"
            disabled={active || libraryCount == null}
            onClick={() => showList(library.current)}
          >
            <Icon icon={Layers01Icon} size={17} /> View library
            {libraryCount != null && " (" + libraryCount + ")"}
          </button>
        )}
        {!video && !pendingFailed && pending.length > 0 && (
          <button
            disabled={active}
            onClick={() => showList(unfinished.current)}
          >
            Unfinished imports ({pending.length})
          </button>
        )}
      </div>
      <p>
        {access?.link_import && reviewer
          ? "Add files or download a video from YouTube and other supported sites. Indexing runs locally."
          : "Add a recording to your library. Uploads and indexing stay on this computer."}
      </p>
      <div className="row batch-heading">
        {access?.local_import &&
          reviewer &&
          access.link_import === undefined && (
            <small>
              Restart the local API and refresh to import YouTube and other
              video links.
            </small>
          )}
        {access?.link_import && reviewer && (
          <div
            className="source-picker"
            role="group"
            aria-label="Recording source"
          >
            <button
              aria-pressed={!linkMode}
              disabled={locked}
              onClick={() => switchSource(false)}
            >
              <Icon icon={FileVideoIcon} size={17} />
              Files
            </button>
            <button
              aria-pressed={linkMode}
              disabled={locked || hasTransfer(key)}
              onClick={() => switchSource(true)}
            >
              <Icon icon={Link01Icon} size={17} />
              Video link
            </button>
          </div>
        )}
        {!linkMode && (
          <>
            <button disabled={locked} onClick={() => folder.current?.click()}>
              Choose folder
            </button>
            <small>
              Or select several recordings together. Matching SRT files are
              paired by name.
            </small>
            <input
              hidden
              type="file"
              multiple
              aria-label="Recording folder"
              ref={(el) => {
                folder.current = el;
                el?.setAttribute("webkitdirectory", "");
              }}
              onChange={(e) => choose(e.target.files, true)}
            />
          </>
        )}
      </div>
      <div
        className="ingest-form"
        onDragEnter={(e) => {
          if (!locked && e.dataTransfer.types.includes("Files"))
            e.currentTarget.dataset.drop = "";
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null))
            delete e.currentTarget.dataset.drop;
        }}
        onDragEnd={(e) => {
          delete e.currentTarget.dataset.drop;
        }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          delete e.currentTarget.dataset.drop;
          choose(e.dataTransfer.files);
        }}
      >
        <section className="panel card">
          {reopened ? (
            <h2>
              <Icon icon={FileVideoIcon} size={19} />
              {reopened.title}
            </h2>
          ) : linkMode ? (
            <VideoLinkInput
              address={address}
              downloaded={downloaded}
              active={active}
              submit={startDownload}
              change={(value) => {
                setAddress(value);
                setError("");
                setStatus("");
              }}
            />
          ) : (
            <>
              <h2>
                <Icon icon={FileVideoIcon} size={19} />
                Media file
              </h2>
              <label className={"file-field" + (media ? " attached" : "")}>
                {media ? (
                  <Checkmark size={36} key={media.name} />
                ) : (
                  <MediaFan />
                )}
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
                  multiple
                  aria-label="Media file"
                  accept=".mp4,.m4v,.mov,.mkv,.webm,.mp3,.m4a,.wav,.srt"
                  onChange={(e) => choose(e.target.files)}
                />
              </label>
            </>
          )}
          {previewId ? (
            <CaptionPreview
              preview={preview}
              source={downloaded?.subtitle_source}
              speech={!!access?.speech}
              disabled={active}
            />
          ) : downloaded || reopened ? (
            <p>
              {subtitle
                ? "Attached subtitles · " + subtitle.name
                : reopened
                  ? "No subtitles attached."
                  : "No usable captions were found on the site."}
            </p>
          ) : (
            <>
              <h2>
                <Icon icon={SubtitleIcon} size={19} />
                Subtitles · Optional
              </h2>
              <label
                key={subtitle ? "attached-srt" : "empty-srt"}
                className={"file-field" + (subtitle ? " attached" : "")}
              >
                {subtitle ? (
                  <Checkmark size={27} key={subtitle.name} />
                ) : (
                  <Icon icon={SubtitleIcon} size={28} />
                )}
                <b>{subtitle?.name ?? "Choose or drop an SRT file"}</b>
                <small>
                  {linkMode
                    ? "A UTF-8 SRT up to 4 MiB takes priority over site captions."
                    : media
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
            </>
          )}
          {video &&
            reviewer &&
            access?.local_import &&
            available.length > 0 && (
              <AnalysisOptions
                available={available}
                disabled={active}
                selected={selected}
                change={(items) => chooseAnalysis({ video, items })}
              />
            )}
        </section>
        <section className="panel card">
          <h2>
            <Icon icon={Setting06Icon} size={19} />
            Local indexing
          </h2>
          <p>{transcriptPlan()}</p>
          {access && (
            <p>
              {access.local_retrieval
                ? "SigLIP 2 indexes video even without speech or subtitles. It samples each second and adds frames at visual changes."
                : "Visual indexing is unavailable. Video frames will not be searchable."}
            </p>
          )}
          {!reopened && (
            <label>
              Source language
              {hasTransfer(key) && (
                <small>Cancel the transfer to change its language.</small>
              )}
              <select
                disabled={locked || hasTransfer(key)}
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
          )}
          <hr />
          <h2>
            <Icon icon={ShieldCheckIcon} size={19} />
            Permissions
          </h2>
          <p>
            {video
              ? "By approving, you confirm the recording and subtitles contain no personal data. You authorize local playback, search and the selected analyses."
              : "Review the recording before indexing. The installed analyses are selected by default. You can change them before approval."}
          </p>
          {access && (!access.local_import || !reviewer) && (
            <p role="alert">Local ingestion requires the local owner.</p>
          )}
          {linkMode && active && !video && (
            <progress aria-label="Downloading video" />
          )}
          {!linkMode && size > 0 && (
            <>
              <progress
                className={uploading ? "in-button" : undefined}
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
            {!video && linkMode && (
              <>
                <button
                  className="primary"
                  type="submit"
                  form="video-link"
                  disabled={active || !address.trim()}
                >
                  {active ? "Downloading…" : "Download video"}
                </button>
                {active && (
                  <button onClick={() => download.current?.abort()}>
                    Cancel download
                  </button>
                )}
              </>
            )}
            {!video && !linkMode && (
              <>
                <button
                  disabled={active}
                  className="primary transfer-button"
                  aria-busy={uploading}
                  onClick={start}
                >
                  {uploading && (
                    <span
                      aria-hidden
                      className="transfer-fill"
                      style={{ transform: `scaleX(${progress / size})` }}
                    />
                  )}
                  {cancelling
                    ? "Cancelling…"
                    : uploading
                      ? progress === size
                        ? "Checking recording…"
                        : "Uploading " +
                          Math.floor((100 * progress) / size) +
                          "%"
                      : hasTransfer(key)
                        ? media
                          ? "Resume upload"
                          : "Reselect recording"
                        : media
                          ? "Start upload"
                          : "Choose recording"}
                </button>
                {uploading ? (
                  <button
                    onClick={() => {
                      paused.current = true;
                    }}
                  >
                    Pause
                  </button>
                ) : (
                  !active &&
                  hasTransfer(key) && (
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
                  disabled={
                    active ||
                    (!!previewId &&
                      (!preview.sample || (preview.whisper && !access.speech)))
                  }
                >
                  Approve and index
                </button>
                <button
                  disabled={active}
                  onClick={() => {
                    setVideo("");
                    setDownloaded(undefined);
                    if (linkMode) attach(undefined);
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
                  downloaded?.title ??
                  media?.name ??
                  pending.find((r) => r.id === video)?.title ??
                  "recording",
              }}
              done={() => {
                setVideo("");
                setDownloaded(undefined);
                if (linkMode) attach(undefined);
                setStatus("Upload deleted");
                setError("");
                setProgress(0);
              }}
            />
          )}
          <span role="status">
            {status ||
              (!video && !media && hasTransfer(key)
                ? "Reselect the same recording and any subtitles to resume in this tab."
                : "")}
          </span>
          {error && <p role="alert">{error}</p>}
        </section>
      </div>
      {canRead && (
        <section
          className="ingest-library"
          ref={library}
          tabIndex={-1}
          aria-label="Library recordings"
          inert={active}
        >
          <Recordings
            api={api}
            root={root}
            snapshot={snapshot}
            ingest
            onCount={setLibraryCount}
          />
        </section>
      )}
      {!video && pendingFailed && (
        <p role="alert">
          Could not load unfinished imports.{" "}
          <button onClick={() => refreshPending((n) => n + 1)}>Retry</button>
        </p>
      )}
      {!video && !pendingFailed && pending.length > 0 && (
        <section
          className="panel card ingest-unfinished"
          tabIndex={-1}
          ref={unfinished}
        >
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
                    switchSource(false);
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
              <Recovery
                api={api}
                root={root}
                title={row.title}
                jobs={row.resumable}
                disabled={active}
              />
            </div>
          ))}
        </section>
      )}
    </section>
  );
}

function AnalysisOptions({
  available,
  selected,
  disabled,
  change,
}: {
  available: string[];
  selected: string[];
  disabled: boolean;
  change: (items: string[]) => void;
}) {
  if (!available.length) return null;
  return (
    <fieldset className="additional-analysis" disabled={disabled}>
      <legend>Multimodal indexing</legend>
      <div className="row">
        <button
          type="button"
          aria-pressed={selected.length === available.length}
          onClick={() => change(available)}
        >
          All available
        </button>
        <button
          type="button"
          aria-pressed={!selected.length}
          onClick={() => change([])}
        >
          Core only
        </button>
        <small className="end">
          {selected.length} of {available.length} selected
        </small>
      </div>
      <small>
        Frames and captions use the core index. Choose which other signals to
        include. Jobs shows progress for each available stream.
      </small>
      <div className="signal-options">
        {available.map((kind) => (
          <label key={kind}>
            <input
              type="checkbox"
              checked={selected.includes(kind)}
              onChange={(e) =>
                change(
                  e.target.checked
                    ? [...selected, kind]
                    : selected.filter((k) => k !== kind),
                )
              }
            />
            {enrichments[kind as keyof typeof enrichments]}
          </label>
        ))}
      </div>
      <small>
        Similar faces and voices are grouped separately within this recording.
        Review the groups in Faces &amp; voices. Silent videos skip audio
        analysis. Select a target in Tracking &amp; masks to create a SAM mask.
      </small>
    </fieldset>
  );
}
