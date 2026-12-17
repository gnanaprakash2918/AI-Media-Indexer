import React, { useCallback, useEffect, useMemo, useState } from "react";
import { api, fmtTimecode } from "../api/client";
import type { EntityItem } from "../types";

interface EntitiesPageProps {
  onOpenClip: (videoId: string, startMs: number) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const EntitiesPage: React.FC<EntitiesPageProps> = ({ onOpenClip, onNotify }) => {
  const [entities, setEntities] = useState<EntityItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busyId, setBusyId] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [unnamedOnly, setUnnamedOnly] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);

  const [draftNames, setDraftNames] = useState<Record<string, string>>({});
  const [draftColors, setDraftColors] = useState<Record<string, string>>({});
  const [appearances, setAppearances] = useState<
    Array<{ id: string; video_id: string; video_title: string; start_ms: number; end_ms: number }>
  >([]);
  const [activeEntityName, setActiveEntityName] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const list = await api.listEntities(false);
      setEntities(list);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load entities");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const visibleEntities = useMemo(() => {
    const q = filter.trim().toLowerCase();
    return entities.filter((e) => {
      if (unnamedOnly && e.is_named) return false;
      if (q && !e.name.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [entities, filter, unnamedOnly]);

  const handleRename = async (ent: EntityItem) => {
    const nextName = (draftNames[ent.id] ?? ent.name).trim();
    const nextColor = draftColors[ent.id] ?? ent.color ?? "#ef4444";
    if (!nextName) return;
    setBusyId(ent.id);
    try {
      await api.nameEntity(ent.id, nextName, nextColor);
      await load();
      onNotify(`Saved "${nextName}" (${nextColor})`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Rename failed", "error");
    } finally {
      setBusyId(null);
    }
  };

  const handleMergeSelected = async () => {
    if (selectedIds.length < 2) return;
    const [targetId, ...sourceIds] = selectedIds;
    setBusyId("merge");
    try {
      await api.mergeEntities(targetId, sourceIds);
      setSelectedIds([]);
      await load();
      onNotify(`Merged ${sourceIds.length + 1} entity clusters`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Merge failed", "error");
    } finally {
      setBusyId(null);
    }
  };

  const inspectAppearances = async (ent: EntityItem) => {
    setBusyId(ent.id);
    try {
      const res = await api.entityAppearances(ent.id);
      setActiveEntityName(res.entity.name);
      setAppearances(res.appearances);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed to load appearances", "error");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <header className="page-header">
        <h1>People & Speakers</h1>
        <p>Name tracked people to highlight them with red bounding boxes and resolve speaker labels.</p>
      </header>

      <div className="surface-card" style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center" }}>
        <label htmlFor="ent-filter" className="visually-hidden">
          Filter people by name
        </label>
        <input
          id="ent-filter"
          type="search"
          className="input"
          style={{ maxWidth: 260 }}
          placeholder="Filter people..."
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        />
        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem", fontSize: "0.85rem" }}>
          <input type="checkbox" checked={unnamedOnly} onChange={(e) => setUnnamedOnly(e.target.checked)} />
          Unnamed only
        </label>
        {selectedIds.length >= 2 && (
          <button
            type="button"
            className="btn btn-primary"
            disabled={busyId === "merge"}
            onClick={() => void handleMergeSelected()}
          >
            Merge {selectedIds.length} Selected
          </button>
        )}
      </div>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
          <button type="button" className="btn" onClick={() => void load()}>
            Retry
          </button>
        </div>
      )}

      {loading ? (
        <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
          <div className="skeleton" style={{ width: "50%" }} />
          <div className="skeleton" style={{ width: "80%" }} />
        </div>
      ) : visibleEntities.length === 0 ? (
        <div className="surface-card" style={{ color: "var(--text-secondary)" }}>
          No tracked people match your filter yet. Index a video with entity tracking enabled to populate clusters.
        </div>
      ) : (
        <div className="table-wrapper" tabIndex={0} role="region" aria-label="Tracked people and entities">
          <table>
            <thead>
              <tr>
                <th>Merge</th>
                <th>Entity / Name</th>
                <th>Box Color</th>
                <th>Status</th>
                <th>Track Frames</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {visibleEntities.map((ent) => (
                <tr key={ent.id}>
                  <td data-label="Merge">
                    <input
                      type="checkbox"
                      aria-label={`Select ${ent.name} for merge`}
                      checked={selectedIds.includes(ent.id)}
                      onChange={(e) =>
                        setSelectedIds((prev) =>
                          e.target.checked ? [...prev, ent.id] : prev.filter((id) => id !== ent.id)
                        )
                      }
                    />
                  </td>
                  <th>
                    <input
                      className="input"
                      style={{ maxWidth: 220 }}
                      aria-label={`Name for ${ent.name}`}
                      value={draftNames[ent.id] ?? ent.name}
                      onChange={(e) => setDraftNames({ ...draftNames, [ent.id]: e.target.value })}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && !e.nativeEvent.isComposing && e.keyCode !== 229) {
                          e.preventDefault();
                          void handleRename(ent);
                        }
                      }}
                    />
                  </th>
                  <td data-label="Box Color">
                    <input
                      type="color"
                      aria-label={`Bounding box color for ${ent.name}`}
                      value={draftColors[ent.id] ?? ent.color ?? "#ef4444"}
                      onChange={(e) => setDraftColors({ ...draftColors, [ent.id]: e.target.value })}
                    />
                  </td>
                  <td data-label="Status">
                    <span className="pill" style={{ borderColor: ent.is_named ? ent.color : "var(--border-color)" }}>
                      {ent.is_named ? "Named" : "Unnamed"}
                    </span>
                  </td>
                  <td data-label="Track Frames" className="tabular">
                    {ent.track_points}
                  </td>
                  <td data-label="Actions">
                    <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={busyId === ent.id}
                        onClick={() => void handleRename(ent)}
                      >
                        Save Name
                      </button>
                      <button
                        type="button"
                        className="btn"
                        disabled={busyId === ent.id}
                        onClick={() => void inspectAppearances(ent)}
                      >
                        Appearances
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {appearances.length > 0 && (
        <div className="surface-card" style={{ display: "grid", gap: "0.5rem" }}>
          <h2>Appearances for {activeEntityName}</h2>
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
            {appearances.map((a) => (
              <button
                key={a.id}
                type="button"
                className="btn tabular"
                onClick={() => onOpenClip(a.video_id, a.start_ms)}
              >
                {a.video_title} · {fmtTimecode(a.start_ms)} – {fmtTimecode(a.end_ms)}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
