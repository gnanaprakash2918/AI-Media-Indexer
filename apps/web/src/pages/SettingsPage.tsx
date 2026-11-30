import React, { useEffect, useState } from "react";
import { fetchSystemInfo, updateLibrarySettings } from "../api/client";
import { MoonIcon, SettingsIcon, SunIcon } from "../components/Icons";
import type { LibrarySummary, SystemInfoResponse } from "../types";
import {
  getSystemDarkMatches,
  type ColorSchemePreference,
} from "../utils/theme";

export interface SettingsPageProps {
  library: LibrarySummary | null;
  colorScheme: ColorSchemePreference;
  onChangeColorScheme: (next: ColorSchemePreference) => void;
  onLibraryUpdated: (lib: LibrarySummary) => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({
  library,
  colorScheme,
  onChangeColorScheme,
  onLibraryUpdated,
  onNotify,
}) => {
  const [sysInfo, setSysInfo] = useState<SystemInfoResponse | null>(null);
  const [systemDark, setSystemDark] = useState<boolean>(() => getSystemDarkMatches());
  const [savingFace, setSavingFace] = useState(false);

  useEffect(() => {
    fetchSystemInfo().then(setSysInfo).catch(() => undefined);
    if (!window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = (e: MediaQueryListEvent) => setSystemDark(e.matches);
    mq.addEventListener("change", listener);
    return () => mq.removeEventListener("change", listener);
  }, []);

  const handleToggleFaceId = async () => {
    if (!library || savingFace) return;
    setSavingFace(true);
    try {
      const updated = await updateLibrarySettings(library.id, {
        face_id_enabled: !library.face_id_enabled,
      });
      onLibraryUpdated(updated);
      onNotify(
        `Face ID tracking ${updated.face_id_enabled ? "enabled" : "disabled"} for "${updated.name}"`,
        "success"
      );
    } catch (err) {
      onNotify(`Failed to update library: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setSavingFace(false);
    }
  };

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1 className="page-title">Settings</h1>
          <p className="page-subtitle">
            Appearance preferences, privacy opt-in flags, and locked embedding manifest.
          </p>
        </div>
      </div>

      <div className="dashboard-split">
        <section className="panel-card">
          <h2 className="panel-title-row">
            <span className="mini-icon-box tone-violet">
              {colorScheme === "dark" || (colorScheme === "system" && systemDark) ? (
                <MoonIcon size={15} />
              ) : (
                <SunIcon size={15} />
              )}
            </span>
            Appearance & Color Scheme
          </h2>
          <p className="muted-meta">
            Follows your OS setting by default. Overriding pins the scheme in local storage while
            keeping video viewports cinema-dark.
          </p>

          <fieldset className="theme-fieldset">
            <legend>Color scheme preference</legend>
            <div className="choice-grid">
              {(
                [
                  {
                    id: "system" as const,
                    title: "System",
                    sub: systemDark ? "OS Dark" : "OS Light",
                    icon: <SettingsIcon size={16} />,
                  },
                  {
                    id: "light" as const,
                    title: "Light",
                    sub: "Crisp daylight studio",
                    icon: <SunIcon size={16} />,
                  },
                  {
                    id: "dark" as const,
                    title: "Dark",
                    sub: "Low-glare cinema",
                    icon: <MoonIcon size={16} />,
                  },
                ]
              ).map((opt) => (
                <label key={opt.id} className="choice-card">
                  <input
                    type="radio"
                    name="color-scheme-pref"
                    value={opt.id}
                    checked={colorScheme === opt.id}
                    onChange={() => onChangeColorScheme(opt.id)}
                  />
                  <span className="mini-icon-box tone-blue">{opt.icon}</span>
                  <span className="choice-copy">
                    <strong>{opt.title}</strong>
                    <span className="muted-meta">{opt.sub}</span>
                  </span>
                </label>
              ))}
            </div>
          </fieldset>

          <hr className="section-divider" />

          <h2 className="panel-title-row">
            <span className="mini-icon-box tone-pink">
              <SettingsIcon size={15} />
            </span>
            Library Privacy & Face Recognition
          </h2>
          {library ? (
            <div className="stack-form">
              <p className="muted-meta">Active library: {library.name}</p>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={library.face_id_enabled}
                  disabled={savingFace}
                  onChange={handleToggleFaceId}
                />
                <span>
                  Enable opt-in Face Detection & Clustering (Stage 3 @ 2 fps inside people events)
                </span>
              </label>
            </div>
          ) : (
            <p className="empty-state">Select a library first.</p>
          )}
        </section>

        <section className="panel-card">
          <h2 className="panel-title-row">
            <span className="mini-icon-box tone-cyan">
              <SettingsIcon size={15} />
            </span>
            Hardware Profile & Model Manifest
          </h2>
          {sysInfo ? (
            <dl className="kv-list">
              <dt>Profile</dt>
              <dd>
                <code>{sysInfo.profile_path}</code>
              </dd>
              <dt>Object Storage</dt>
              <dd>
                <code>{sysInfo.storage_backend}</code>
              </dd>
              <dt>Qdrant URL</dt>
              <dd>
                <code>{sysInfo.qdrant_url}</code>
              </dd>
              <dt>Locked Models</dt>
              <dd>
                <pre className="json-preview" role="region" aria-label="Manifest details" tabIndex={0}>
                  <code>{JSON.stringify(sysInfo.manifest, null, 2)}</code>
                </pre>
              </dd>
            </dl>
          ) : (
            <div className="empty-state">Loading system profile…</div>
          )}
        </section>
      </div>
    </div>
  );
};
