import type {
  EntityItem,
  NamedEntityBox,
  RuntimeSettings,
  SearchResponse,
  TranscriptLine,
  VideoSummary,
} from "../types";

const BASE = "/api";

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`${res.status}: ${txt}`);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<{ status: string; profile: string }>("/health"),
  ready: () => req<{ ready: boolean; postgres: boolean; qdrant: boolean; vllm_base_url: string; vllm_model: string }>("/ready"),
  listVideos: () => req<VideoSummary[]>("/videos"),
  uploadVideo: (file: File, domain = "general") => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("domain", domain);
    return req<VideoSummary>("/videos/upload", { method: "POST", body: fd });
  },
  scanDirectory: (directory: string, domain = "general") =>
    req<VideoSummary[]>("/videos/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ directory, domain, recursive: true }),
    }),
  videoJobs: (videoId: string) =>
    req<Array<{ id: string; stage: string; status: string; attempt: number; error_message: string | null }>>(
      `/videos/${videoId}/jobs`
    ),
  pauseVideo: (videoId: string) => req(`/videos/${videoId}/pause`, { method: "POST" }),
  resumeVideo: (videoId: string) => req(`/videos/${videoId}/resume`, { method: "POST" }),
  cancelVideo: (videoId: string) => req(`/videos/${videoId}/cancel`, { method: "POST" }),
  deleteVideo: (videoId: string) => req(`/videos/${videoId}`, { method: "DELETE" }),

  search: (query: string, opts: { verify?: boolean; use_planner?: boolean; limit?: number } = {}) =>
    req<SearchResponse>("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, limit: opts.limit ?? 20, verify: !!opts.verify, use_planner: !!opts.use_planner }),
    }),

  streamSearch: (
    query: string,
    opts: { verify: boolean; use_planner?: boolean },
    onHits: (data: SearchResponse) => void,
    onDone: () => void,
    onError?: (err: string) => void
  ) => {
    const qs = new URLSearchParams({
      query,
      verify: String(opts.verify),
    });
    const es = new EventSource(`${BASE}/search/stream?${qs.toString()}`);
    const safeParse = (raw: string): SearchResponse | null => {
      try {
        return JSON.parse(raw) as SearchResponse;
      } catch {
        return null;
      }
    };
    es.addEventListener("hits", (e) => {
      const parsed = safeParse((e as MessageEvent).data);
      if (parsed) onHits(parsed);
    });
    es.addEventListener("patch", (e) => {
      const parsed = safeParse((e as MessageEvent).data);
      if (parsed) onHits(parsed);
    });
    es.addEventListener("done", () => {
      es.close();
      onDone();
    });
    es.onerror = () => {
      es.close();
      onError?.("Search stream disconnected");
      onDone();
    };
    return () => es.close();
  },

  timeline: (videoId: string) =>
    req<{
      video_id: string;
      events: Array<{
        id: string;
        start_ms: number;
        end_ms: number;
        best_frame_ms: number | null;
        caption: string;
        transcript_text: string;
        ocr_text: string;
      }>;
      transcript: TranscriptLine[];
    }>(`/videos/${videoId}/timeline`),

  overlays: (videoId: string, params: { entity_name?: string; named_only?: boolean } = {}) => {
    const qs = new URLSearchParams();
    if (params.entity_name) qs.set("entity_name", params.entity_name);
    if (params.named_only) qs.set("named_only", "true");
    return req<{ overlays: NamedEntityBox[] }>(`/videos/${videoId}/overlays?${qs.toString()}`);
  },

  speakers: (videoId: string) =>
    req<{
      speakers: Array<{ speaker_id: string; name: string; entity_id: string | null; color: string }>;
      transcript: TranscriptLine[];
    }>(`/videos/${videoId}/speakers`),

  listEntities: (namedOnly = false) => req<EntityItem[]>(`/entities?named_only=${namedOnly}`),
  videoEntities: (videoId: string) => req<EntityItem[]>(`/videos/${videoId}/entities`),
  nameEntity: (entityId: string, name: string, color = "#ef4444") =>
    req<EntityItem>(`/entities/${entityId}/name`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, color }),
    }),
  mergeEntities: (targetId: string, sourceIds: string[]) =>
    req("/entities/merge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ target_entity_id: targetId, source_entity_ids: sourceIds }),
    }),
  linkSpeaker: (videoId: string, speakerId: string, entityId: string) =>
    req("/entities/link-speaker", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: videoId, speaker_id: speakerId, entity_id: entityId }),
    }),

  hierarchy: (videoId: string) =>
    req<{
      global_summary: string;
      themes: string[];
      chapters: Array<{ id: string; title: string; summary: string; start_ms: number; end_ms: number }>;
      scenes: Array<{ id: string; title: string; summary: string; start_ms: number; end_ms: number }>;
    }>(`/videos/${videoId}/hierarchy`),

  socialGraph: (videoId?: string) =>
    req<{
      nodes: Array<{ id: string; name: string; color: string; is_named: boolean }>;
      edges: Array<{ source: string; target: string; co_occurrence_count: number; shared_duration_ms: number }>;
    }>(`/graph/social${videoId ? `?video_id=${videoId}` : ""}`),

  entityAppearances: (entityId: string) =>
    req<{
      entity: { id: string; name: string; color: string };
      appearances: Array<{ id: string; video_id: string; video_title: string; start_ms: number; end_ms: number }>;
    }>(`/entities/${entityId}/appearances`),

  cctvEvents: (videoId: string) =>
    req<{
      events: Array<{
        id: string;
        camera_id: string;
        rule_type: string;
        track_id: string;
        start_ms: number;
        end_ms: number;
        wall_clock_start: string | null;
        metadata: Record<string, unknown>;
      }>;
    }>(`/cctv/videos/${videoId}/events`),

  askAgent: (question: string, mode: "vrag" | "haven") =>
    req<{
      mode: string;
      model: string;
      answer: string;
      citations: Array<{ video_id: string; start_ms: number; end_ms: number; label?: string }>;
      steps?: Array<{ step: number; thought: string; tool: string; observation: Record<string, unknown> }>;
    }>("/agent/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode }),
    }),

  feedback: (videoId: string, verdict: "correct" | "wrong" | "note", eventId?: string | null, query = "", note = "") =>
    req("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id: videoId, event_id: eventId ?? null, query, verdict, note }),
    }),

  listSavedSearches: () => req<Array<{ id: string; name: string; query: string }>>("/saved-searches"),
  saveSearch: (name: string, query: string) =>
    req("/saved-searches", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, query }),
    }),
  deleteSavedSearch: (savedId: string) => req(`/saved-searches/${savedId}`, { method: "DELETE" }),

  createExport: (body: {
    video_id: string;
    start_ms: number;
    end_ms: number;
    redaction_mode: "blur" | "pixelate" | "solid";
    redact_entity_ids: string[];
    manual_boxes: Array<{ x1: number; y1: number; x2: number; y2: number }>;
    fast_copy: boolean;
  }) =>
    req<{ id: string; status: string }>("/exports", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  listExports: () =>
    req<Array<{ id: string; video_id: string; start_ms: number; end_ms: number; status: string; error_message: string | null }>>(
      "/exports"
    ),

  getSettings: () => req<RuntimeSettings>("/system/settings"),
  updateSettings: (patch: Partial<RuntimeSettings> & { vllm_api_key?: string }) =>
    req<RuntimeSettings>("/system/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
};

export function fmtTimecode(ms: number): string {
  const totalS = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(totalS / 3600);
  const m = Math.floor((totalS % 3600) / 60);
  const s = totalS % 60;
  return h > 0
    ? `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`
    : `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
