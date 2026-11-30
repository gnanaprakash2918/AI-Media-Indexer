import React, { useCallback, useEffect, useId, useState } from "react";
import {
  fetchLibraryFaces,
  mergeFaceClusters,
  renameFaceCluster,
} from "../api/client";
import { AccessibleTabs } from "../components/AccessibleTabs";
import { FacesIcon, PlayIcon } from "../components/Icons";
import { ModalDialog } from "../components/ModalDialog";
import type { FaceClusterSummary, FaceTrackItem } from "../types";
import { formatMsToTimecode } from "../utils/timecode";

export interface FacesPageProps {
  libraryId: string;
  onOpenVideo: (videoId: string, startMs: number, endMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const FacesPage: React.FC<FacesPageProps> = ({
  libraryId,
  onOpenVideo,
  onNotify,
}) => {
  const [faceEnabled, setFaceEnabled] = useState(false);
  const [unresolved, setUnresolved] = useState<FaceTrackItem[]>([]);
  const [named, setNamed] = useState<FaceTrackItem[]>([]);
  const [clusters, setClusters] = useState<FaceClusterSummary[]>([]);
  const [activeTab, setActiveTab] = useState("clusters");

  const [renameTarget, setRenameTarget] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [mergeTarget, setMergeTarget] = useState<string | null>(null);
  const [mergeDestination, setMergeDestination] = useState("");

  const renameInputId = useId();
  const mergeSelectId = useId();

  const refresh = useCallback(() => {
    if (!libraryId) return;
    fetchLibraryFaces(libraryId)
      .then((res) => {
        setFaceEnabled(res.face_id_enabled);
        setUnresolved(res.unresolved);
        setNamed(res.named);
        setClusters(res.clusters);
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
      await renameFaceCluster(libraryId, renameTarget, renameValue.trim());
      onNotify(`Named cluster ${renameTarget} as "${renameValue.trim()}"`, "success");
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
      await mergeFaceClusters(libraryId, mergeTarget, mergeDestination);
      onNotify(`Merged ${mergeTarget} into ${mergeDestination}`, "success");
      setMergeTarget(null);
      refresh();
    } catch (err) {
      onNotify(`Merge failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const renderTrackGrid = (items: FaceTrackItem[]) =>
    items.length === 0 ? (
      <div className="empty-state">No face tracks in this view.</div>
    ) : (
      <div className="card-grid">
        {items.map((item) => (
          <article key={item.id} className="entity-tile">
            <div className="entity-tile-head">
              <span className="entity-identity">
                <span className="entity-avatar tone-pink">
                  <FacesIcon size={15} />
                </span>
                <strong>{item.name || item.cluster_id}</strong>
              </span>
              <span className="muted-meta">{item.video_title}</span>
            </div>
            <div className="entity-tile-meta">
              <code>
                {formatMsToTimecode(item.start_ms)} – {formatMsToTimecode(item.end_ms)}
              </code>
            </div>
            <div className="entity-tile-actions">
              <button
                type="button"
                className="btn-xs"
                onClick={() => onOpenVideo(item.video_id, item.start_ms, item.end_ms)}
              >
                <PlayIcon size={13} />
                <span>Inspect</span>
              </button>
              <button
                type="button"
                className="btn-xs"
                onClick={() => {
                  setRenameTarget(item.cluster_id);
                  setRenameValue(item.name || "");
                }}
              >
                Label
              </button>
            </div>
          </article>
        ))}
      </div>
    );

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1 className="page-title">People & Face Clusters</h1>
          <p className="page-subtitle">
            Review tracked face clusters (opt-in commercial-safe pipeline) and assign canonical names.
          </p>
        </div>
        <span className={`status-chip ${faceEnabled ? "status-ok" : "status-warn"}`}>
          <span className="status-dot" aria-hidden="true" />
          Face ID: {faceEnabled ? "Enabled" : "Opt-out (Settings to enable)"}
        </span>
      </div>

      <AccessibleTabs
        label="Face cluster views"
        activeTabId={activeTab}
        onSelectTab={setActiveTab}
        tabs={[
          {
            id: "clusters",
            label: "Clusters",
            badge: clusters.length,
            content:
              clusters.length === 0 ? (
                <div className="empty-state">
                  No face clusters recorded yet. Enable Face ID in Settings and run Stage 3 perception.
                </div>
              ) : (
                <div className="card-grid">
                  {clusters.map((cl) => (
                    <article key={cl.cluster_id} className="entity-tile">
                      <div className="entity-tile-head">
                        <span className="entity-identity">
                          <span className="entity-avatar tone-pink">
                            <FacesIcon size={15} />
                          </span>
                          <strong>{cl.name || cl.cluster_id}</strong>
                        </span>
                        <span className="badge-pill">{cl.track_count} tracks</span>
                      </div>
                      <div className="entity-tile-meta">ID: {cl.cluster_id}</div>
                      <div className="entity-tile-actions">
                        <button
                          type="button"
                          className="btn-xs"
                          onClick={() => {
                            setRenameTarget(cl.cluster_id);
                            setRenameValue(cl.name || "");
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
            id: "unresolved",
            label: "Unresolved",
            badge: unresolved.length,
            content: renderTrackGrid(unresolved),
          },
          {
            id: "named",
            label: "Named",
            badge: named.length,
            content: renderTrackGrid(named),
          },
        ]}
      />

      <ModalDialog
        open={renameTarget !== null}
        title={`Name Face Cluster (${renameTarget ?? ""})`}
        onClose={() => setRenameTarget(null)}
      >
        <form className="stack-form" onSubmit={handleRenameSubmit}>
          <div className="form-field">
            <label htmlFor={renameInputId}>Person Name</label>
            <input
              id={renameInputId}
              type="text"
              className="text-input"
              value={renameValue}
              onChange={(e) => setRenameValue(e.target.value)}
              placeholder="e.g. Dr. Priya"
              required
            />
          </div>
          <div className="modal-actions-row">
            <button type="submit" className="primary-btn">
              Save Canonical Name
            </button>
          </div>
        </form>
      </ModalDialog>

      <ModalDialog
        open={mergeTarget !== null}
        title={`Merge Cluster ${mergeTarget ?? ""}`}
        onClose={() => setMergeTarget(null)}
      >
        <form className="stack-form" onSubmit={handleMergeSubmit}>
          <div className="form-field">
            <label htmlFor={mergeSelectId}>Target Cluster</label>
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
                    {c.name || c.cluster_id} ({c.track_count} tracks)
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
