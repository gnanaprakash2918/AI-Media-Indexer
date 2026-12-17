import React, { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import { DiarizedTranscript } from "../components/DiarizedTranscript";
import { LightDialog } from "../components/LightDialog";
import { VideoPlayerOverlay, type SeekRequest } from "../components/VideoPlayerOverlay";
import type { EntityItem, NamedEntityBox, TranscriptLine, VideoSummary } from "../types";

interface PlayerReviewPageProps {
  videos: VideoSummary[];
  selectedVideoId: string;
  seekRequest: SeekRequest;
  onSelectVideo: (id: string) => void;
  onSendToEditor: (videoId: string, startMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const PlayerReviewPage: React.FC<PlayerReviewPageProps> = ({
  videos,
  selectedVideoId,
  seekRequest,
  onSelectVideo,
  onSendToEditor,
  onNotify,
}) => {
  const [overlays, setOverlays] = useState<NamedEntityBox[]>([]);
  const [events, setEvents] = useState<Array<{ id: string; start_ms: number; end_ms: number; caption: string }>>([]);
  const [transcript, setTranscript] = useState<TranscriptLine[]>([]);
  const [entities, setEntities] = useState<EntityItem[]>([]);
  const [currentMs, setCurrentMs] = useState(seekRequest.ms);
  const [localSeek, setLocalSeek] = useState<SeekRequest>(seekRequest);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  const [namingTarget, setNamingTarget] = useState<{ id: string; name: string } | null>(null);
  const [nameColor, setNameColor] = useState("#ef4444");
  const [speakerTarget, setSpeakerTarget] = useState<string | null>(null);
  const [chosenEntityId, setChosenEntityId] = useState("");

  const activeVideo = videos.find((v) => v.id === selectedVideoId) || videos[0];

  useEffect(() => {
    setLocalSeek(seekRequest);
    setCurrentMs(seekRequest.ms);
  }, [seekRequest]);

  const loadVideoData = useCallback(async (vid: string) => {
    setLoading(true);
    setError("");
    try {
      const [tl, ov, spk, ents] = await Promise.all([
        api.timeline(vid),
        api.overlays(vid),
        api.speakers(vid),
        api.videoEntities(vid),
      ]);
      setEvents(tl.events);
      setOverlays(ov.overlays);
      setTranscript(spk.transcript.length ? spk.transcript : tl.transcript);
      setEntities(ents);
      setChosenEntityId(ents[0]?.id || "");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load media timeline");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (activeVideo) {
      void loadVideoData(activeVideo.id);
    }
  }, [activeVideo?.id, loadVideoData]);

  if (!activeVideo) {
    return (
      <div>
        <header className="page-header">
          <h1>Player & Transcript</h1>
          <p>Review tracked entity overlays and speaker-attributed transcripts.</p>
        </header>
        <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
          No videos available yet. Upload or scan media in Sources & Jobs first.
        </div>
      </div>
    );
  }

  const handleSaveName = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!namingTarget || !namingTarget.name.trim()) return;
    setSaving(true);
    try {
      await api.nameEntity(namingTarget.id, namingTarget.name.trim(), nameColor);
      setNamingTarget(null);
      await loadVideoData(activeVideo.id);
      onNotify("Entity named and bounding-box highlight updated", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not name entity", "error");
    } finally {
      setSaving(false);
    }
  };

  const handleBindSpeaker = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!speakerTarget || !chosenEntityId) return;
    setSaving(true);
    try {
      await api.linkSpeaker(activeVideo.id, speakerTarget, chosenEntityId);
      setSpeakerTarget(null);
      await loadVideoData(activeVideo.id);
      onNotify("Speaker linked to tracked person", "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Could not bind speaker", "error");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <header className="page-header">
        <h1>Player & Transcript</h1>
        <p>Inspect tracked entity boxes, click any spoken line to seek, and assign speaker names.</p>
      </header>

      <div style={{ display: "flex", gap: "0.75rem", alignItems: "center", flexWrap: "wrap" }}>
        <label htmlFor="player-video-select" style={{ fontWeight: 600 }}>
          Media:
        </label>
        <select
          id="player-video-select"
          className="select"
          style={{ maxWidth: 340 }}
          value={activeVideo.id}
          onChange={(e) => onSelectVideo(e.target.value)}
        >
          {videos.map((v) => (
            <option key={v.id} value={v.id}>
              {v.title} ({v.status})
            </option>
          ))}
        </select>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => onSendToEditor(activeVideo.id, currentMs)}
        >
          Trim & Redact Clip
        </button>
        <a className="btn" href={`/api/media/${activeVideo.id}/subtitles.srt`} download>
          Download SRT
        </a>
        <a className="btn" href={`/api/media/${activeVideo.id}/subtitles.vtt`} download>
          Download VTT
        </a>
      </div>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
          <button type="button" className="btn" onClick={() => void loadVideoData(activeVideo.id)}>
            Retry
          </button>
        </div>
      )}

      <div className="player-grid">
        <div className="surface-card">
          <VideoPlayerOverlay
            videoId={activeVideo.id}
            durationMs={activeVideo.duration_ms}
            seekRequest={localSeek}
            overlays={overlays}
            events={events}
            onTimeUpdateMs={setCurrentMs}
            onQuickNameTrack={(entityId, curName, curColor) => {
              setNameColor(curColor || "#ef4444");
              setNamingTarget({ id: entityId, name: curName });
            }}
          />
        </div>

        {loading && !transcript.length ? (
          <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
            <div className="skeleton" style={{ width: "55%" }} />
            <div className="skeleton" style={{ width: "90%" }} />
            <div className="skeleton" style={{ width: "75%" }} />
          </div>
        ) : (
          <DiarizedTranscript
            lines={transcript}
            currentMs={currentMs}
            onSeek={(ms) => setLocalSeek((prev) => ({ ms, nonce: prev.nonce + 1 }))}
            onAssignSpeaker={(spkId) => setSpeakerTarget(spkId)}
          />
        )}
      </div>

      <LightDialog open={namingTarget !== null} title="Name Tracked Entity" onClose={() => setNamingTarget(null)}>
        <form onSubmit={handleSaveName} style={{ display: "grid", gap: "0.75rem" }}>
          <label>
            Name
            <input
              className="input"
              required
              value={namingTarget?.name || ""}
              onChange={(e) => namingTarget && setNamingTarget({ ...namingTarget, name: e.target.value })}
            />
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            Bounding box color
            <input type="color" value={nameColor} onChange={(e) => setNameColor(e.target.value)} />
          </label>
          <button type="submit" className="btn btn-primary" disabled={saving}>
            {saving ? "Saving..." : "Save Name & Highlight"}
          </button>
        </form>
      </LightDialog>

      <LightDialog open={speakerTarget !== null} title={`Assign Speaker ${speakerTarget ?? ""}`} onClose={() => setSpeakerTarget(null)}>
        <form onSubmit={handleBindSpeaker} style={{ display: "grid", gap: "0.75rem" }}>
          {entities.length === 0 ? (
            <p style={{ margin: 0, color: "var(--text-secondary)" }}>
              No tracked people exist in this video yet. Run enrichment or enable entity tracking in Settings.
            </p>
          ) : (
            <label>
              Link to tracked person
              <select className="select" value={chosenEntityId} onChange={(e) => setChosenEntityId(e.target.value)}>
                {entities.map((ent) => (
                  <option key={ent.id} value={ent.id}>
                    {ent.name}
                  </option>
                ))}
              </select>
            </label>
          )}
          <button type="submit" className="btn btn-primary" disabled={saving || entities.length === 0}>
            {saving ? "Linking..." : "Bind Speaker"}
          </button>
        </form>
      </LightDialog>
    </div>
  );
};
