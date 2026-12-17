import React, { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type { RuntimeSettings } from "../types";

interface SettingsPageProps {
  theme: "system" | "light" | "dark";
  onChangeTheme: (t: "system" | "light" | "dark") => void;
  onNotify: (msg: string, tone?: "info" | "success" | "error") => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ theme, onChangeTheme, onNotify }) => {
  const [cfg, setCfg] = useState<RuntimeSettings | null>(null);
  const [readyInfo, setReadyInfo] = useState<{ ready: boolean; postgres: boolean; qdrant: boolean } | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);
  const [apiKeyDraft, setApiKeyDraft] = useState("");

  const loadSettings = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const [s, r] = await Promise.all([api.getSettings(), api.ready()]);
      setCfg(s);
      setReadyInfo(r);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load system settings");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cfg) return;
    setSaving(true);
    try {
      const updated = await api.updateSettings({
        ami_profile: cfg.ami_profile,
        vllm_base_url: cfg.vllm_base_url,
        vllm_model: cfg.vllm_model,
        enable_entity_tracking: cfg.enable_entity_tracking,
        enable_diarization: cfg.enable_diarization,
        enable_ocr: cfg.enable_ocr,
        ...(apiKeyDraft ? { vllm_api_key: apiKeyDraft } : {}),
      });
      setCfg(updated);
      setApiKeyDraft("");
      onNotify(`Saved endpoint: ${updated.vllm_model} @ ${updated.vllm_base_url}`, "success");
    } catch (err) {
      onNotify(err instanceof Error ? err.message : "Failed to save settings", "error");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      <header className="page-header">
        <h1>Settings</h1>
        <p>Configure Gemma 4 / vLLM inference endpoints, indexing toggles, and appearance.</p>
      </header>

      {error && (
        <div role="alert" className="alert-banner alert-error">
          <span>{error}</span>
          <button type="button" className="btn" onClick={() => void loadSettings()}>
            Retry
          </button>
        </div>
      )}

      {loading && !cfg && (
        <div className="surface-card" style={{ display: "grid", gap: "0.6rem" }}>
          <div className="skeleton" style={{ width: "50%" }} />
          <div className="skeleton" style={{ width: "75%" }} />
        </div>
      )}

      {cfg && (
        <>
          <div className="surface-card" style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", alignItems: "center" }}>
            <span className="pill">
              Embeddings: {cfg.embedding_model} ({cfg.embedding_dim}-d {cfg.embedding_dtype})
            </span>
            <span className="pill">ASR: {cfg.asr_model}</span>
            {readyInfo && (
              <>
                <span className={`pill ${readyInfo.postgres ? "pill-success" : "pill-danger"}`}>
                  Postgres: {readyInfo.postgres ? "Connected" : "Offline"}
                </span>
                <span className={`pill ${readyInfo.qdrant ? "pill-success" : "pill-danger"}`}>
                  Qdrant: {readyInfo.qdrant ? "Connected" : "Offline"}
                </span>
              </>
            )}
            <label style={{ marginInlineStart: "auto", display: "inline-flex", alignItems: "center", gap: "0.4rem", fontSize: "0.85rem" }}>
              Theme
              <select
                className="select"
                style={{ maxWidth: 140 }}
                value={theme}
                onChange={(e) => onChangeTheme(e.target.value as "system" | "light" | "dark")}
              >
                <option value="system">System</option>
                <option value="light">Light</option>
                <option value="dark">Dark</option>
              </select>
            </label>
          </div>

          <form className="surface-card" onSubmit={handleSave} style={{ display: "grid", gap: "0.75rem" }}>
            <h2>Model Endpoint & Indexing Profile</h2>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.75rem" }}>
              <label>
                Profile
                <select
                  className="select"
                  value={cfg.ami_profile}
                  onChange={(e) => setCfg({ ...cfg, ami_profile: e.target.value })}
                >
                  {cfg.available_profiles.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                vLLM / OpenAI-Compatible Base URL
                <input
                  type="url"
                  className="input"
                  required
                  value={cfg.vllm_base_url}
                  onChange={(e) => setCfg({ ...cfg, vllm_base_url: e.target.value })}
                />
              </label>
              <label>
                Model Name (Gemma 4 or compatible)
                <input
                  className="input"
                  required
                  value={cfg.vllm_model}
                  onChange={(e) => setCfg({ ...cfg, vllm_model: e.target.value })}
                />
              </label>
              <label>
                Optional API Key
                <input
                  type="password"
                  className="input"
                  placeholder={cfg.has_vllm_api_key ? "Configured (leave blank to keep)" : "None"}
                  value={apiKeyDraft}
                  onChange={(e) => setApiKeyDraft(e.target.value)}
                />
              </label>
            </div>

            <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", fontSize: "0.9rem" }}>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <input
                  type="checkbox"
                  checked={cfg.enable_entity_tracking}
                  onChange={(e) => setCfg({ ...cfg, enable_entity_tracking: e.target.checked })}
                />
                Entity Tracking (Red Boxes)
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <input
                  type="checkbox"
                  checked={cfg.enable_diarization}
                  onChange={(e) => setCfg({ ...cfg, enable_diarization: e.target.checked })}
                />
                Speaker Diarization
              </label>
              <label style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
                <input
                  type="checkbox"
                  checked={cfg.enable_ocr}
                  onChange={(e) => setCfg({ ...cfg, enable_ocr: e.target.checked })}
                />
                Selective OCR
              </label>
            </div>

            <div>
              <button type="submit" className="btn btn-primary" disabled={saving}>
                {saving ? "Saving..." : "Apply Settings"}
              </button>
            </div>
          </form>
        </>
      )}
    </div>
  );
};
