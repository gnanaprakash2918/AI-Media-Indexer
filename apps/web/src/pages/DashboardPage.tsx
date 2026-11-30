import React, { useEffect, useState } from "react";
import { fetchHealth, fetchLibraryJobs, fetchLibraryStats } from "../api/client";
import {
  EntityIcon,
  EventIcon,
  FacesIcon,
  PlayIcon,
  VideoIcon,
  VoicesIcon,
} from "../components/Icons";
import { ResponsiveTable } from "../components/ResponsiveTable";
import type { ChunkJobItem, LibraryStatsResponse, VideoSummary } from "../types";
import type { PageId } from "../utils/timecode";

export interface DashboardPageProps {
  libraryId: string;
  videos: VideoSummary[];
  onNavigate: (page: PageId) => void;
  onOpenVideo: (videoId: string, startMs?: number, endMs?: number) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({
  libraryId,
  videos,
  onNavigate,
  onOpenVideo,
}) => {
  const [stats, setStats] = useState<LibraryStatsResponse | null>(null);
  const [jobs, setJobs] = useState<ChunkJobItem[]>([]);
  const [healthOk, setHealthOk] = useState<boolean | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((h) => setHealthOk(h.status === "ok"))
      .catch(() => setHealthOk(false));
  }, []);

  useEffect(() => {
    if (!libraryId) return;
    let active = true;
    const load = () => {
      fetchLibraryStats(libraryId)
        .then((s) => {
          if (active) setStats(s);
        })
        .catch(() => undefined);
      fetchLibraryJobs(libraryId)
        .then((res) => {
          if (active) setJobs(res.jobs.slice(0, 12));
        })
        .catch(() => undefined);
    };
    load();
    const id = window.setInterval(load, 8000);
    return () => {
      active = false;
      window.clearInterval(id);
    };
  }, [libraryId]);

  const statTiles = [
    {
      label: "Indexed Videos",
      value: stats?.videos ?? videos.length,
      tone: "tone-blue",
      icon: <VideoIcon size={22} />,
    },
    {
      label: "Semantic Events",
      value: stats?.events ?? 0,
      tone: "tone-violet",
      icon: <EventIcon size={22} />,
    },
    {
      label: "Canonical Entities",
      value: stats?.entities ?? 0,
      tone: "tone-cyan",
      icon: <EntityIcon size={22} />,
    },
    {
      label: "Face Tracks",
      value: stats?.faces ?? 0,
      tone: "tone-pink",
      icon: <FacesIcon size={22} />,
    },
    {
      label: "Voice Profiles",
      value: stats?.voices ?? 0,
      tone: "tone-emerald",
      icon: <VoicesIcon size={22} />,
    },
  ];

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1 className="page-title">Dashboard</h1>
          <p className="page-subtitle">
            Overview of your media library, multimodal index, and worker pipeline.
          </p>
        </div>
        <div className="page-actions">
          <span className={`status-chip ${healthOk ? "status-ok" : "status-warn"}`}>
            <span className="status-dot" aria-hidden="true" />
            {healthOk === null ? "Checking API" : healthOk ? "API Ready" : "API Offline"}
          </span>
          <button
            type="button"
            className="primary-btn"
            onClick={() => onNavigate("ingest")}
          >
            <PlayIcon size={15} />
            <span>Ingest Media</span>
          </button>
        </div>
      </div>

      <section aria-label="Library statistics" className="stats-grid">
        {statTiles.map((tile) => (
          <article key={tile.label} className="card stat-card">
            <div className={`stat-icon-box ${tile.tone}`}>{tile.icon}</div>
            <div className="stat-meta">
              <span className="stat-value">{tile.value}</span>
              <span className="stat-label">{tile.label}</span>
            </div>
          </article>
        ))}
      </section>

      <div className="dashboard-split">
        <section className="panel-card">
          <div className="panel-card-header">
            <h2>Recent Videos</h2>
            <button
              type="button"
              className="ctrl-btn"
              onClick={() => onNavigate("search")}
            >
              Open Search Studio
            </button>
          </div>
          {videos.length === 0 ? (
            <div className="empty-state">
              No videos in this library yet. Upload an asset from Ingest to begin indexing.
            </div>
          ) : (
            <ul className="compact-list">
              {videos.slice(0, 8).map((v) => (
                <li key={v.video_id} className="compact-list-row">
                  <div className="compact-main">
                    <strong className="compact-title">{v.title || v.video_id.slice(0, 8)}</strong>
                    <span className="muted-meta">
                      {Math.round(v.duration_ms / 1000)}s · {v.status}
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn-xs"
                    onClick={() =>
                      onOpenVideo(v.video_id, 0, Math.min(v.duration_ms || 4000, 4000))
                    }
                  >
                    <PlayIcon size={13} />
                    <span>Review</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel-card">
          <div className="panel-card-header">
            <h2>Pipeline Execution Queue</h2>
            <span className="muted-meta">
              Done: {stats?.jobs.done ?? 0} · Pending: {stats?.jobs.pending ?? 0} · Failed:{" "}
              {stats?.jobs.failed ?? 0}
            </span>
          </div>
          <ResponsiveTable
            caption="Worker pipeline chunk executions"
            columns={[
              { key: "video", label: "Video" },
              { key: "stage", label: "Stage" },
              { key: "status", label: "Status" },
              { key: "retries", label: "Retries" },
            ]}
            rows={jobs}
            rowKey={(j) => j.id}
            renderRowHeader={(j) => j.video_title}
            renderCell={(j, col) => {
              if (col === "stage") return <code>{j.stage}</code>;
              if (col === "status") {
                return <span className={`badge-pill badge-${j.status}`}>{j.status}</span>;
              }
              return String(j.retries);
            }}
            emptyMessage="No queued or completed worker jobs yet."
          />
        </section>
      </div>
    </div>
  );
};
