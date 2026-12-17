import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, fmtTimecode } from "../api/client";
import { LightDialog } from "../components/LightDialog";
import type { VideoSummary } from "../types";

interface IngestPageProps {
  videos: VideoSummary[];
  onRefresh: () => Promise<void>;
  onOpenClip: (videoId: string, startMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const IngestPage: React.FC<IngestPageProps> = ({ videos, onRefresh, onOpenClip, onNotify }) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [directory, setDirectory] = useState("");
  const [domain, setDomain] = useState("general");
  const [busy, setBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState<VideoSummary | null>(null);
  const [jobsByVideo, setJobsByVideo] = useState<
    Record<string, Array<{ stage: string; status: string; attempt: number }>>
  >({});

  const loadJobs = useCallback(async () => {
    try {
      const entries = await Promise.all(
        videos.map(async (v) => [v.id, await api.videoJobs(v.id)] as const)
      );
      setJobsByVideo(Object.fromEntries(entries));
    } catch {
      // Non-fatal job poll error
    }
  }, [videos]);

  useEffect(() => {
    if (videos.length) void loadJobs();
  }, [videos, loadJobs]);

  useEffect(() => {
    const hasActive = videos.some((v) => v.status !== "indexed");
    if (!hasActive || !videos.length) return;
    const timer = setInterval(() => {
      void onRefresh();
      void loadJobs();
    }, 4000);
    return () => clearInterval(timer);
  }, [videos, onRefresh, loadJobs]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setBusy(true);
    try {
      await api.uploadVideo(file, domain);
      await onRefresh();
      onNotify(`Uploaded ${file.name}`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : `Upload failed for ${file.name}`, "error");
    } finally {
      setBusy(false);
      e.target.value = "";
    }
  };

  const handleScan = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!directory.trim()) return;
    setBusy(true);
    try {
      const added = await api.scanDirectory(directory.trim(), domain);
      await onRefresh();
      onNotify(`Registered ${added.length} media file(s)`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Scan failed", "error");
    } finally {
      setBusy(false);
    }
  };

  const runRowAction = async (fn: () => Promise<unknown>, okMsg: string) => {
    setBusy(true);
    try {
      await fn();
      await onRefresh();
      await loadJobs();
      onNotify(okMsg, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Action failed", "error");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <header className="page-header">
        <h1>Sources & Jobs</h1>
        <p>Upload videos or scan local directories, and monitor indexing pipeline stages.</p>
      </header>

      <div className="surface-card" style={{ display: "grid", gap: "0.75rem" }}>
        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
          <label htmlFor="ingest-domain" style={{ fontSize: "0.85rem", fontWeight: 600 }}>
            Content profile:
          </label>
          <select
            id="ingest-domain"
            className="select"
            style={{ maxWidth: 160 }}
            value={domain}
            onChange={(e) => setDomain(e.target.value)}
          >
            <option value="general">General</option>
            <option value="lecture">Lecture</option>
            <option value="cctv">CCTV</option>
          </select>
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*,audio/*"
            style={{ display: "none" }}
            onChange={handleUpload}
          />
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy}
            onClick={() => fileInputRef.current?.click()}
          >
            {busy ? "Working..." : "Upload Media File"}
          </button>
          <button type="button" className="btn" style={{ marginInlineStart: "auto" }} onClick={() => { void onRefresh(); void loadJobs(); }}>
            Refresh
          </button>
        </div>

        <form onSubmit={handleScan} style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <label htmlFor="scan-dir" className="visually-hidden">
            Local folder path to scan
          </label>
          <input
            id="scan-dir"
            className="input"
            required
            style={{ flex: "1 1 260px" }}
            placeholder="Scan local folder path (e.g. D:\Videos\Archive)..."
            value={directory}
            onChange={(e) => setDirectory(e.target.value)}
          />
          <button type="submit" className="btn" disabled={busy}>
            Scan Directory
          </button>
        </form>
      </div>

      {videos.length === 0 ? (
        <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
          No media indexed yet. Upload a video or scan a local directory above to get started.
        </div>
      ) : (
        <div className="table-wrapper" tabIndex={0} role="region" aria-label="Ingested videos and job stages">
          <table>
            <thead>
              <tr>
                <th>Title</th>
                <th>Domain</th>
                <th>Duration</th>
                <th>Status</th>
                <th>Stages</th>
                <th>Controls</th>
              </tr>
            </thead>
            <tbody>
              {videos.map((v) => {
                const jobs = jobsByVideo[v.id] || [];
                return (
                  <tr key={v.id}>
                    <th>
                      <button
                        type="button"
                        className="btn"
                        style={{ border: 0, padding: 0, fontWeight: 600, background: "transparent" }}
                        onClick={() => onOpenClip(v.id, 0)}
                      >
                        {v.title}
                      </button>
                    </th>
                    <td data-label="Domain">{v.domain}</td>
                    <td data-label="Duration" className="tabular">{fmtTimecode(v.duration_ms)}</td>
                    <td data-label="Status">
                      <span className={`pill ${v.status === "indexed" ? "pill-success" : ""}`}>{v.status}</span>
                    </td>
                    <td data-label="Stages">
                      <div style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap" }}>
                        {jobs.map((j, idx) => (
                          <span key={idx} className="pill">
                            {j.stage}: {j.status}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td data-label="Controls">
                      <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="btn"
                          disabled={busy}
                          aria-label={`Pause jobs for ${v.title}`}
                          onClick={() => void runRowAction(() => api.pauseVideo(v.id), `Paused ${v.title}`)}
                        >
                          Pause
                        </button>
                        <button
                          type="button"
                          className="btn"
                          disabled={busy}
                          aria-label={`Resume jobs for ${v.title}`}
                          onClick={() => void runRowAction(() => api.resumeVideo(v.id), `Resumed ${v.title}`)}
                        >
                          Resume
                        </button>
                        <button
                          type="button"
                          className="btn btn-danger"
                          disabled={busy}
                          aria-label={`Delete ${v.title}`}
                          onClick={() => setConfirmDelete(v)}
                        >
                          Delete
                        </button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <LightDialog open={confirmDelete !== null} title="Confirm Delete Video" onClose={() => setConfirmDelete(null)}>
        <div style={{ display: "grid", gap: "0.85rem" }}>
          <p style={{ margin: 0 }}>
            Permanently delete <strong>{confirmDelete?.title}</strong> and all indexed events, tracks, and embeddings?
          </p>
          <div style={{ display: "flex", gap: "0.5rem", justifyContent: "flex-end" }}>
            <button type="button" className="btn" onClick={() => setConfirmDelete(null)}>
              Cancel
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={busy}
              onClick={async () => {
                if (!confirmDelete) return;
                const target = confirmDelete;
                setConfirmDelete(null);
                await runRowAction(() => api.deleteVideo(target.id), `Deleted ${target.title}`);
              }}
            >
              Delete Permanently
            </button>
          </div>
        </div>
      </LightDialog>
    </div>
  );
};
