import React, { useCallback, useEffect, useState } from "react";
import { api, fmtTimecode } from "../api/client";
import { VideoPlayerOverlay, type SeekRequest } from "../components/VideoPlayerOverlay";
import type { EntityItem, NamedEntityBox, VideoSummary } from "../types";

interface EditorPageProps {
  videos: VideoSummary[];
  initialClip: { videoId: string; startMs: number; endMs: number } | null;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const EditorPage: React.FC<EditorPageProps> = ({ videos, initialClip, onNotify }) => {
  const [videoId, setVideoId] = useState(initialClip?.videoId || videos[0]?.id || "");
  const [startSec, setStartSec] = useState(initialClip ? Math.floor(initialClip.startMs / 1000) : 0);
  const [endSec, setEndSec] = useState(initialClip ? Math.ceil(initialClip.endMs / 1000) : 10);
  const [mode, setMode] = useState<"blur" | "pixelate" | "solid">("blur");
  const [fastCopy, setFastCopy] = useState(false);
  const [entities, setEntities] = useState<EntityItem[]>([]);
  const [overlays, setOverlays] = useState<NamedEntityBox[]>([]);
  const [selectedEnts, setSelectedEnts] = useState<string[]>([]);
  const [manualBoxes, setManualBoxes] = useState<Array<{ x1: number; y1: number; x2: number; y2: number }>>([]);
  const [playheadMs, setPlayheadMs] = useState(initialClip?.startMs ?? 0);
  const [seekReq, setSeekReq] = useState<SeekRequest>({ ms: initialClip?.startMs ?? 0, nonce: 1 });
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [exports, setExports] = useState<
    Array<{ id: string; video_id: string; status: string; start_ms: number; end_ms: number; error_message: string | null }>
  >([]);

  const activeVid = videoId || videos[0]?.id || "";
  const activeVideo = videos.find((v) => v.id === activeVid);
  const maxSec = activeVideo && activeVideo.duration_ms > 0 ? Math.ceil(activeVideo.duration_ms / 1000) : 36000;

  useEffect(() => {
    if (initialClip) {
      setVideoId(initialClip.videoId);
      setStartSec(Math.floor(initialClip.startMs / 1000));
      setEndSec(Math.max(1, Math.ceil(initialClip.endMs / 1000)));
      setSelectedEnts([]);
      setManualBoxes([]);
      setSeekReq((p) => ({ ms: initialClip.startMs, nonce: p.nonce + 1 }));
    }
  }, [initialClip]);

  const refresh = useCallback(async () => {
    setError("");
    try {
      const [ents, ovs, exps] = await Promise.all([
        activeVid ? api.videoEntities(activeVid) : Promise.resolve([]),
        activeVid ? api.overlays(activeVid) : Promise.resolve({ overlays: [] }),
        api.listExports(),
      ]);
      setEntities(ents);
      setOverlays(ovs.overlays);
      setExports(exps as typeof exports);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load editor data");
    }
  }, [activeVid]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!exports.some((e) => e.status === "pending" || e.status === "running")) return;
    const t = setInterval(() => void refresh(), 2500);
    return () => clearInterval(t);
  }, [exports, refresh]);

  const handleVideoChange = (nextVid: string) => {
    setVideoId(nextVid);
    setSelectedEnts([]);
    setManualBoxes([]);
    setStartSec(0);
    setEndSec(10);
    setSeekReq((p) => ({ ms: 0, nonce: p.nonce + 1 }));
  };

  const toggleEnt = (id: string) => {
    setSelectedEnts((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const handleExport = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeVid) return;
    if (endSec <= startSec) {
      setError("End time must be greater than Start time.");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      await api.createExport({
        video_id: activeVid,
        start_ms: Math.round(startSec * 1000),
        end_ms: Math.round(endSec * 1000),
        redaction_mode: mode,
        redact_entity_ids: selectedEnts,
        manual_boxes: manualBoxes,
        fast_copy: fastCopy && selectedEnts.length === 0 && manualBoxes.length === 0,
      });
      onNotify("Clip export queued", "success");
      await refresh();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Export request failed";
      setError(msg);
      onNotify(msg, "error");
    } finally {
      setSubmitting(false);
    }
  };

  if (!videos.length) {
    return (
      <div>
        <header className="page-header">
          <h1>Clip Redaction & Export</h1>
          <p>Trim clips and automatically blur or mask tracked people and manual regions.</p>
        </header>
        <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
          Upload a video first to trim or redact clips.
        </div>
      </div>
    );
  }

  const videoTitleById = Object.fromEntries(videos.map((v) => [v.id, v.title]));

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <header className="page-header">
        <h1>Clip Redaction & Export</h1>
        <p>Preview redaction boxes, set In/Out trim points from the playhead, and export MP4 clips.</p>
      </header>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
          <button type="button" className="btn" onClick={() => setError("")}>
            Dismiss
          </button>
        </div>
      )}

      <div className="surface-card" style={{ display: "grid", gap: "0.75rem" }}>
        <VideoPlayerOverlay
          videoId={activeVid}
          durationMs={activeVideo?.duration_ms || 0}
          seekRequest={seekReq}
          overlays={overlays}
          events={[]}
          onTimeUpdateMs={setPlayheadMs}
        />
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button type="button" className="btn" onClick={() => setStartSec(Math.floor(playheadMs / 1000))}>
            Set Start ({fmtTimecode(playheadMs)})
          </button>
          <button type="button" className="btn" onClick={() => setEndSec(Math.max(startSec + 1, Math.ceil(playheadMs / 1000)))}>
            Set End ({fmtTimecode(playheadMs)})
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setManualBoxes((prev) => [...prev, { x1: 0.3, y1: 0.2, x2: 0.7, y2: 0.6 }])}
          >
            + Add Center Redact Box ({manualBoxes.length})
          </button>
          {manualBoxes.length > 0 && (
            <button type="button" className="btn" onClick={() => setManualBoxes([])}>
              Clear Manual Boxes
            </button>
          )}
        </div>
      </div>

      <form className="surface-card" onSubmit={handleExport} style={{ display: "grid", gap: "0.75rem" }}>
        <h2>Export Settings</h2>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(160px, 1fr))", gap: "0.75rem" }}>
          <label>
            Video
            <select className="select" value={activeVid} onChange={(e) => handleVideoChange(e.target.value)}>
              {videos.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.title}
                </option>
              ))}
            </select>
          </label>
          <label>
            Start (sec)
            <input
              type="number"
              min={0}
              max={maxSec}
              step={0.5}
              className="input"
              aria-invalid={endSec <= startSec ? "true" : "false"}
              value={startSec}
              onChange={(e) => setStartSec(Number(e.target.value))}
            />
          </label>
          <label>
            End (sec)
            <input
              type="number"
              min={0.5}
              max={maxSec}
              step={0.5}
              className="input"
              aria-invalid={endSec <= startSec ? "true" : "false"}
              value={endSec}
              onChange={(e) => setEndSec(Number(e.target.value))}
            />
          </label>
          <label>
            Redaction Style
            <select className="select" value={mode} onChange={(e) => setMode(e.target.value as "blur" | "pixelate" | "solid")}>
              <option value="blur">Gaussian Blur</option>
              <option value="pixelate">Pixelate</option>
              <option value="solid">Solid Mask</option>
            </select>
          </label>
        </div>

        {entities.length > 0 && (
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
            <span style={{ fontSize: "0.85rem", fontWeight: 600 }}>Auto-redact tracked people:</span>
            {entities.map((ent) => (
              <label key={ent.id} className="pill" style={{ cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={selectedEnts.includes(ent.id)}
                  onChange={() => toggleEnt(ent.id)}
                />
                {ent.name}
              </label>
            ))}
          </div>
        )}

        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", fontSize: "0.85rem" }}>
          <input
            type="checkbox"
            checked={fastCopy && selectedEnts.length === 0 && manualBoxes.length === 0}
            onChange={(e) => setFastCopy(e.target.checked)}
            disabled={selectedEnts.length > 0 || manualBoxes.length > 0}
          />
          Fast copy (no re-encode; disabled when redaction boxes are active)
        </label>

        <div>
          <button type="submit" className="btn btn-primary" disabled={submitting || endSec <= startSec}>
            {submitting ? "Exporting..." : "Export Clip"}
          </button>
        </div>
      </form>

      <div className="surface-card" style={{ display: "grid", gap: "0.5rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2>Export Jobs</h2>
          <button type="button" className="btn" onClick={() => void refresh()}>
            Refresh
          </button>
        </div>
        {exports.length === 0 ? (
          <span style={{ color: "var(--text-secondary)" }}>No exports created yet.</span>
        ) : (
          exports.map((ex) => (
            <div key={ex.id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
              <div>
                <strong>{videoTitleById[ex.video_id] || "Clip"}</strong>{" "}
                <span className="tabular">
                  ({fmtTimecode(ex.start_ms)} – {fmtTimecode(ex.end_ms)})
                </span>{" "}
                <span className={`pill ${ex.status === "done" ? "pill-success" : ex.status === "failed" ? "pill-danger" : ""}`}>
                  {ex.status}
                </span>
                {ex.error_message && (
                  <span style={{ marginInlineStart: "0.5rem", color: "var(--danger)", fontSize: "0.82rem" }}>
                    {ex.error_message}
                  </span>
                )}
              </div>
              {ex.status === "done" && (
                <a className="btn btn-primary" href={`/api/exports/${ex.id}/download`} download>
                  Download MP4
                </a>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  );
};
