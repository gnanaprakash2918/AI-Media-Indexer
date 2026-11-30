import type {
  AgentQueryResponse,
  ChunkJobItem,
  EventContextResponse,
  FeedbackCreateRequest,
  FeedbackResponse,
  LibraryFacesResponse,
  LibraryStatsResponse,
  LibrarySummary,
  LibraryVoicesResponse,
  OverlayResponse,
  SearchHit,
  SystemInfoResponse,
  VideoSummary,
  VideoTimelineResponse,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(path), init);
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`HTTP ${res.status}: ${detail || res.statusText}`);
  }
  return (await res.json()) as T;
}

export function fetchLibraries(): Promise<LibrarySummary[]> {
  return fetchJson<LibrarySummary[]>("/libraries");
}

export function fetchLibraryVideos(libraryId: string): Promise<VideoSummary[]> {
  return fetchJson<VideoSummary[]>(`/libraries/${libraryId}/videos`);
}

export function fetchVideoTimeline(
  libraryId: string,
  videoId: string
): Promise<VideoTimelineResponse> {
  return fetchJson<VideoTimelineResponse>(
    `/libraries/${libraryId}/videos/${videoId}/timeline`
  );
}

export function fetchVideoOverlays(
  libraryId: string,
  videoId: string,
  params?: { t_ms?: number; start_ms?: number; end_ms?: number; step_ms?: number }
): Promise<OverlayResponse> {
  const qs = new URLSearchParams();
  if (params?.t_ms !== undefined) qs.set("t_ms", String(Math.round(params.t_ms)));
  if (params?.start_ms !== undefined) qs.set("start_ms", String(Math.round(params.start_ms)));
  if (params?.end_ms !== undefined) qs.set("end_ms", String(Math.round(params.end_ms)));
  if (params?.step_ms !== undefined) qs.set("step_ms", String(Math.round(params.step_ms)));
  const qStr = qs.toString();
  return fetchJson<OverlayResponse>(
    `/libraries/${libraryId}/videos/${videoId}/overlays${qStr ? `?${qStr}` : ""}`
  );
}

export function fetchEventContext(
  libraryId: string,
  videoId: string,
  eventId: string
): Promise<EventContextResponse> {
  return fetchJson<EventContextResponse>(
    `/libraries/${libraryId}/videos/${videoId}/events/${eventId}/context`
  );
}

export async function fetchSpritesVtt(
  libraryId: string,
  videoId: string
): Promise<string | null> {
  const res = await fetch(apiUrl(`/libraries/${libraryId}/videos/${videoId}/sprites.vtt`));
  if (!res.ok) return null;
  return await res.text();
}

export function submitFeedback(payload: FeedbackCreateRequest): Promise<FeedbackResponse> {
  return fetchJson<FeedbackResponse>("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export interface StreamSearchCallbacks {
  onPage1?: (payload: { elapsed_ms: number; hits: SearchHit[]; route?: Record<string, unknown> }) => void;
  onReranked?: (payload: { elapsed_ms: number; hits: SearchHit[]; reranker_used: boolean }) => void;
  onVerified?: (payload: {
    elapsed_ms: number;
    status: "verified" | "partial" | "not_found";
    refusal_reason: string | null;
    hits: SearchHit[];
  }) => void;
  onError?: (err: Error) => void;
}

/**
 * Subscribe to the progressive 3-stage SSE search endpoint:
 * page_1 -> reranked -> verified
 */
export function streamSearch(
  libraryId: string,
  query: string,
  callbacks: StreamSearchCallbacks,
  options?: { videoId?: string | null; limit?: number; enableVlmVerify?: boolean }
): () => void {
  const qs = new URLSearchParams({
    q: query,
    limit: String(options?.limit ?? 20),
    enable_vlm_verify: String(options?.enableVlmVerify ?? true),
  });
  if (options?.videoId) {
    qs.set("video_id", options.videoId);
  }

  const es = new EventSource(apiUrl(`/libraries/${libraryId}/search/stream?${qs.toString()}`));
  let closed = false;

  const close = () => {
    if (!closed) {
      closed = true;
      es.close();
    }
  };

  es.addEventListener("page_1", (evt: MessageEvent<string>) => {
    try {
      callbacks.onPage1?.(JSON.parse(evt.data));
    } catch (err) {
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  });

  es.addEventListener("reranked", (evt: MessageEvent<string>) => {
    try {
      callbacks.onReranked?.(JSON.parse(evt.data));
    } catch (err) {
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    }
  });

  es.addEventListener("verified", (evt: MessageEvent<string>) => {
    try {
      callbacks.onVerified?.(JSON.parse(evt.data));
    } catch (err) {
      callbacks.onError?.(err instanceof Error ? err : new Error(String(err)));
    } finally {
      close();
    }
  });

  es.onerror = () => {
    if (!closed) {
      close();
      callbacks.onError?.(new Error("Search stream connection failed"));
    }
  };

  return close;
}

export function fetchHealth(): Promise<{ status: string }> {
  return fetchJson<{ status: string }>("/health");
}

export function createLibrary(name: string, faceIdEnabled = false): Promise<LibrarySummary> {
  return fetchJson<LibrarySummary>("/libraries", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name, face_id_enabled: faceIdEnabled }),
  });
}

export function updateLibrarySettings(
  libraryId: string,
  payload: { face_id_enabled?: boolean; name?: string }
): Promise<LibrarySummary> {
  return fetchJson<LibrarySummary>(`/libraries/${libraryId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchLibraryStats(libraryId: string): Promise<LibraryStatsResponse> {
  return fetchJson<LibraryStatsResponse>(`/libraries/${libraryId}/stats`);
}

export function fetchLibraryJobs(libraryId: string): Promise<{ jobs: ChunkJobItem[] }> {
  return fetchJson<{ jobs: ChunkJobItem[] }>(`/libraries/${libraryId}/jobs`);
}

export async function uploadLibraryVideo(
  libraryId: string,
  file: File,
  title?: string,
  priority = 0
): Promise<{ video_id: string; job_status: string }> {
  const form = new FormData();
  form.append("file", file);
  if (title?.trim()) form.append("title", title.trim());
  form.append("priority", String(priority));
  return fetchJson<{ video_id: string; job_status: string }>(`/libraries/${libraryId}/videos`, {
    method: "POST",
    body: form,
  });
}

export function fetchLibraryFaces(libraryId: string): Promise<LibraryFacesResponse> {
  return fetchJson<LibraryFacesResponse>(`/libraries/${libraryId}/faces`);
}

export function renameFaceCluster(
  libraryId: string,
  clusterId: string,
  newName: string
): Promise<{ entity_id: string; name: string; cluster_id: string }> {
  return fetchJson(`/libraries/${libraryId}/faces/rename`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cluster_id: clusterId, new_name: newName }),
  });
}

export function mergeFaceClusters(
  libraryId: string,
  sourceClusterId: string,
  targetClusterId: string
): Promise<{ merged_into: string }> {
  return fetchJson(`/libraries/${libraryId}/faces/merge`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_cluster_id: sourceClusterId,
      target_cluster_id: targetClusterId,
    }),
  });
}

export function fetchLibraryVoices(libraryId: string): Promise<LibraryVoicesResponse> {
  return fetchJson<LibraryVoicesResponse>(`/libraries/${libraryId}/voices`);
}

export function renameVoiceCluster(
  libraryId: string,
  clusterId: string,
  newName: string
): Promise<{ cluster_id: string; display_name: string }> {
  return fetchJson(`/libraries/${libraryId}/voices/rename`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cluster_id: clusterId, new_name: newName }),
  });
}

export function mergeVoiceClusters(
  libraryId: string,
  sourceClusterId: string,
  targetClusterId: string
): Promise<{ merged_into: string }> {
  return fetchJson(`/libraries/${libraryId}/voices/merge`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source_cluster_id: sourceClusterId,
      target_cluster_id: targetClusterId,
    }),
  });
}

export function fetchAgentStatus(): Promise<{ status: string; model: string; tools: string[] }> {
  return fetchJson("/agent/status");
}

export function queryHavenAgent(
  libraryId: string,
  query: string,
  videoId?: string | null
): Promise<AgentQueryResponse> {
  return fetchJson<AgentQueryResponse>(`/libraries/${libraryId}/agent/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query,
      video_id: videoId || null,
      max_steps: 10,
      require_visual_confirm: true,
    }),
  });
}

export function fetchSystemInfo(): Promise<SystemInfoResponse> {
  return fetchJson<SystemInfoResponse>("/system/info");
}
