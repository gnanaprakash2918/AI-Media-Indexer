import React, { useEffect, useId, useState } from "react";
import { createLibrary, fetchLibraryJobs, uploadLibraryVideo } from "../api/client";
import { IngestIcon, SparkleIcon, VideoIcon } from "../components/Icons";
import { ResponsiveTable } from "../components/ResponsiveTable";
import type { ChunkJobItem, LibrarySummary } from "../types";

export interface IngestPageProps {
  libraryId: string;
  onLibraryCreated: (lib: LibrarySummary) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

const STAGE_ORDER = [
  "s0_proxy",
  "s1b_audio",
  "s1a_visual",
  "s2_events",
  "s3_perception",
  "s4_vlm",
  "s5_cohesion",
  "s6_index",
];

export const IngestPage: React.FC<IngestPageProps> = ({
  libraryId,
  onLibraryCreated,
  onNotify,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [priority, setPriority] = useState(0);
  const [uploading, setUploading] = useState(false);

  const [newLibName, setNewLibName] = useState("");
  const [newLibFaceOptIn, setNewLibFaceOptIn] = useState(false);

  const [jobs, setJobs] = useState<ChunkJobItem[]>([]);

  const fileId = useId();
  const titleId = useId();
  const priorityId = useId();
  const libNameId = useId();

  useEffect(() => {
    if (!libraryId) return;
    let active = true;
    const poll = () => {
      fetchLibraryJobs(libraryId)
        .then((res) => {
          if (active) setJobs(res.jobs);
        })
        .catch(() => undefined);
    };
    poll();
    const id = window.setInterval(poll, 4000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [libraryId]);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!libraryId || !selectedFile || uploading) return;
    setUploading(true);
    try {
      const res = await uploadLibraryVideo(libraryId, selectedFile, title, priority);
      onNotify(`Queued video ${res.video_id.slice(0, 8)} (${res.job_status})`, "success");
      setSelectedFile(null);
      setTitle("");
      const updated = await fetchLibraryJobs(libraryId);
      setJobs(updated.jobs);
    } catch (err) {
      onNotify(`Ingest failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setUploading(false);
    }
  };

  const handleCreateLib = async (e: React.FormEvent) => {
    e.preventDefault();
    const clean = newLibName.trim();
    if (!clean) return;
    try {
      const created = await createLibrary(clean, newLibFaceOptIn);
      onLibraryCreated(created);
      onNotify(`Library "${created.name}" ready`, "success");
      setNewLibName("");
    } catch (err) {
      onNotify(`Library creation failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1 className="page-title">Ingest Media</h1>
          <p className="page-subtitle">
            Upload video assets for chunk-parallel indexing (Stage 0 → Stage 6 HAVEN + Qdrant).
          </p>
        </div>
      </div>

      <div className="dashboard-split">
        <section className="panel-card">
          <h2 className="panel-title-row">
            <span className="mini-icon-box tone-blue">
              <IngestIcon size={15} />
            </span>
            Upload Video to Active Library
          </h2>
          <form className="stack-form" onSubmit={handleUpload}>
            <div className="form-field">
              <span className="field-label">Video file</span>
              <label htmlFor={fileId} className="file-dropzone">
                <span className="mini-icon-box tone-cyan">
                  <VideoIcon size={16} />
                </span>
                <span className="file-dropzone-copy">
                  <strong>{selectedFile ? selectedFile.name : "Choose a video asset…"}</strong>
                  <span className="muted-meta">
                    {selectedFile
                      ? `${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB · Click to replace`
                      : "MP4, MKV, MOV, or WebM for chunked Stage 0–6 indexing"}
                  </span>
                </span>
                <input
                  id={fileId}
                  type="file"
                  className="file-dropzone-input"
                  aria-label="Choose video file"
                  accept="video/*,.mp4,.mkv,.mov,.webm"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
                  required
                />
              </label>
            </div>

            <div className="form-field">
              <label htmlFor={titleId}>Title (optional)</label>
              <input
                id={titleId}
                type="text"
                className="text-input"
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="Episode or recording title"
              />
            </div>

            <div className="form-field">
              <label htmlFor={priorityId}>Queue Priority</label>
              <input
                id={priorityId}
                type="number"
                className="text-input"
                value={priority}
                min={-10}
                max={100}
                onChange={(e) => setPriority(Number(e.target.value) || 0)}
              />
            </div>

            <button
              type="submit"
              className="primary-btn"
              disabled={!libraryId || !selectedFile || uploading}
            >
              <IngestIcon size={15} />
              <span>{uploading ? "Uploading…" : "Start Ingestion"}</span>
            </button>
          </form>

          <hr className="section-divider" />

          <h3 className="panel-title-row">
            <span className="mini-icon-box tone-violet">
              <SparkleIcon size={15} />
            </span>
            Create Library
          </h3>
          <form className="stack-form" onSubmit={handleCreateLib}>
            <div className="form-field">
              <label htmlFor={libNameId}>Library Name</label>
              <input
                id={libNameId}
                type="text"
                className="text-input"
                value={newLibName}
                onChange={(e) => setNewLibName(e.target.value)}
                placeholder="e.g. Interviews & Podcasts"
                required
              />
            </div>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={newLibFaceOptIn}
                onChange={(e) => setNewLibFaceOptIn(e.target.checked)}
              />
              <span>Enable opt-in face tracking (privacy gated)</span>
            </label>
            <button type="submit" className="ctrl-btn">
              Create Library
            </button>
          </form>
        </section>

        <section className="panel-card">
          <div className="panel-card-header">
            <h2 className="panel-title-row">
              <span className="mini-icon-box tone-emerald">
                <VideoIcon size={15} />
              </span>
              Pipeline Stage Queue
            </h2>
            <span className="badge-pill">{jobs.length} chunks</span>
          </div>
          <div className="stage-legend">
            {STAGE_ORDER.map((st) => (
              <code key={st} className="stage-chip-mini">
                {st}
              </code>
            ))}
          </div>
          <ResponsiveTable
            caption="Video processing chunk queue"
            columns={[
              { key: "video", label: "Video" },
              { key: "stage", label: "Stage" },
              { key: "status", label: "Status" },
              { key: "progress", label: "Progress" },
            ]}
            rows={jobs}
            rowKey={(j) => j.id}
            renderRowHeader={(j) => `${j.video_title} (#${j.chunk_idx})`}
            renderCell={(j, col) => {
              if (col === "stage") return <code>{j.stage}</code>;
              if (col === "status") {
                return <span className={`badge-pill badge-${j.status}`}>{j.status}</span>;
              }
              const pct =
                j.status === "done"
                  ? 100
                  : j.status === "running"
                    ? 55
                    : j.status === "failed"
                      ? 100
                      : 10;
              return (
                <progress
                  className="inline-progress"
                  value={pct}
                  max={100}
                  aria-label={`${j.stage} ${j.status}`}
                />
              );
            }}
            emptyMessage="Upload a video to see chunk-by-chunk pipeline progress."
          />
        </section>
      </div>
    </div>
  );
};
