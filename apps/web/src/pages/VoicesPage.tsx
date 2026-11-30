import React, { useCallback, useEffect, useId, useState } from "react";
import {
  fetchLibraryVoices,
  mergeVoiceClusters,
  renameVoiceCluster,
} from "../api/client";
import { AccessibleTabs } from "../components/AccessibleTabs";
import { PlayIcon, VoicesIcon } from "../components/Icons";
import { ModalDialog } from "../components/ModalDialog";
import { ResponsiveTable } from "../components/ResponsiveTable";
import type { VoiceClusterSummary, VoiceSegmentItem } from "../types";
import { formatMsToTimecode } from "../utils/timecode";

export interface VoicesPageProps {
  libraryId: string;
  onOpenVideo: (videoId: string, startMs: number, endMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const VoicesPage: React.FC<VoicesPageProps> = ({
  libraryId,
  onOpenVideo,
  onNotify,
}) => {
  const [clusters, setClusters] = useState<VoiceClusterSummary[]>([]);
  const [segments, setSegments] = useState<VoiceSegmentItem[]>([]);
  const [activeTab, setActiveTab] = useState("clusters");

  const [renameTarget, setRenameTarget] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [mergeTarget, setMergeTarget] = useState<string | null>(null);
  const [mergeDestination, setMergeDestination] = useState("");

  const renameInputId = useId();
  const mergeSelectId = useId();

  const refresh = useCallback(() => {
    if (!libraryId) return;
    fetchLibraryVoices(libraryId)
      .then((res) => {
        setClusters(res.clusters);
        setSegments(res.segments);
      })
      .catch(() => undefined);
  }, [libraryId]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleRenameSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!renameTarget || !renameValue.trim()) return;
    try {
      await renameVoiceCluster(libraryId, renameTarget, renameValue.trim());
      onNotify(`Named speaker ${renameTarget} as "${renameValue.trim()}"`, "success");
      setRenameTarget(null);
      setRenameValue("");
      refresh();
    } catch (err) {
      onNotify(`Rename failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleMergeSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!mergeTarget || !mergeDestination || mergeTarget === mergeDestination) return;
    try {
      await mergeVoiceClusters(libraryId, mergeTarget, mergeDestination);
      onNotify(`Merged ${mergeTarget} into ${mergeDestination}`, "success");
      setMergeTarget(null);
      refresh();
    } catch (err) {
      onNotify(`Merge failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1 className="page-title">Speakers & Voice Profiles</h1>
          <p className="page-subtitle">
            Diarized speaker clusters and voice segments bound into HAVEN canonical entities.
          </p>
        </div>
      </div>

      <AccessibleTabs
        label="Voice management views"
        activeTabId={activeTab}
        onSelectTab={setActiveTab}
        tabs={[
          {
            id: "clusters",
            label: "Speaker Clusters",
            badge: clusters.length,
            content:
              clusters.length === 0 ? (
                <div className="empty-state">No speaker clusters indexed yet.</div>
              ) : (
                <div className="card-grid">
                  {clusters.map((cl) => (
                    <article key={cl.cluster_id} className="entity-tile">
                      <div className="entity-tile-head">
                        <span className="entity-identity">
                          <span className="entity-avatar tone-emerald">
                            <VoicesIcon size={15} />
                          </span>
                          <strong>{cl.display_name || cl.cluster_id}</strong>
                        </span>
                        <span className="badge-pill">{cl.segment_count} turns</span>
                      </div>
                      <div className="entity-tile-meta">
                        Duration: {(cl.total_ms / 1000).toFixed(1)}s · {cl.cluster_id}
                      </div>
                      <div className="entity-tile-actions">
                        <button
                          type="button"
                          className="btn-xs"
                          onClick={() => {
                            setRenameTarget(cl.cluster_id);
                            setRenameValue(cl.display_name || "");
                          }}
                        >
                          Rename
                        </button>
                        {clusters.length > 1 && (
                          <button
                            type="button"
                            className="btn-xs"
                            onClick={() => {
                              setMergeTarget(cl.cluster_id);
                              setMergeDestination(
                                clusters.find((c) => c.cluster_id !== cl.cluster_id)?.cluster_id ?? ""
                              );
                            }}
                          >
                            Merge
                          </button>
                        )}
                      </div>
                    </article>
                  ))}
                </div>
              ),
          },
          {
            id: "segments",
            label: "All Voice Turns",
            badge: segments.length,
            content: (
              <ResponsiveTable
                caption="Diarized speaker voice turns"
                columns={[
                  { key: "speaker", label: "Speaker" },
                  { key: "video", label: "Video" },
                  { key: "range", label: "Time Range" },
                  { key: "action", label: "Review" },
                ]}
                rows={segments}
                rowKey={(s) => s.id}
                renderRowHeader={(s) => s.display_name || s.speaker_cluster_id}
                renderCell={(s, col) => {
                  if (col === "video") return s.video_title;
                  if (col === "range") {
                    return (
                      <code>
                        {formatMsToTimecode(s.start_ms)} – {formatMsToTimecode(s.end_ms)}
                      </code>
                    );
                  }
                  return (
                    <button
                      type="button"
                      className="btn-xs"
                      onClick={() => onOpenVideo(s.video_id, s.start_ms, s.end_ms)}
                    >
                      <PlayIcon size={13} />
                      <span>Play</span>
                    </button>
                  );
                }}
                emptyMessage="No diarized speaker turns found."
              />
            ),
          },
        ]}
      />

      <ModalDialog
        open={renameTarget !== null}
        title={`Rename Speaker (${renameTarget ?? ""})`}
        onClose={() => setRenameTarget(null)}
      >
        <form className="stack-form" onSubmit={handleRenameSubmit}>
          <div className="form-field">
            <label htmlFor={renameInputId}>Display Name</label>
            <input
              id={renameInputId}
              type="text"
              className="text-input"
              value={renameValue}
              onChange={(e) => setRenameValue(e.target.value)}
              placeholder="e.g. Host / Priya"
              required
            />
          </div>
          <button type="submit" className="primary-btn">
            Save Speaker Name
          </button>
        </form>
      </ModalDialog>

      <ModalDialog
        open={mergeTarget !== null}
        title={`Merge Speaker ${mergeTarget ?? ""}`}
        onClose={() => setMergeTarget(null)}
      >
        <form className="stack-form" onSubmit={handleMergeSubmit}>
          <div className="form-field">
            <label htmlFor={mergeSelectId}>Target Speaker Cluster</label>
            <select
              id={mergeSelectId}
              className="text-input"
              value={mergeDestination}
              onChange={(e) => setMergeDestination(e.target.value)}
            >
              {clusters
                .filter((c) => c.cluster_id !== mergeTarget)
                .map((c) => (
                  <option key={c.cluster_id} value={c.cluster_id}>
                    {c.display_name || c.cluster_id} ({c.segment_count} turns)
                  </option>
                ))}
            </select>
          </div>
          <button type="submit" className="primary-btn">
            Confirm Merge
          </button>
        </form>
      </ModalDialog>
    </div>
  );
};
