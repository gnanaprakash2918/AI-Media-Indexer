export type NormBoxTuple = [number, number, number, number];

export interface TimeSpanMs {
  start_ms: number;
  end_ms: number;
}

export interface SearchHitMetadata {
  level?: string;
  entity_ids?: string[];
  tags?: string[];
  modality_scores?: Record<string, number>;
  unchecked_constraints?: string[];
  verification_badge?: "verified" | "uncertain" | "not_found";
  verification_confidence?: number;
  verification_reason?: string;
  verification_cache_hit?: boolean;
  [key: string]: unknown;
}

export interface SearchHit {
  media_id: string;
  event_id: string | null;
  scene_id?: string | null;
  span: TimeSpanMs;
  score: number;
  snippet: string;
  metadata: SearchHitMetadata;
}

export type SearchStage = "idle" | "searching" | "page_1" | "reranked" | "verified" | "error";

export interface LibrarySummary {
  id: string;
  name: string;
  face_id_enabled: boolean;
}

export interface VideoSummary {
  video_id: string;
  library_id: string;
  title: string | null;
  status: string;
  duration_ms: number;
  fps: number | null;
  width: number | null;
  height: number | null;
  has_proxy: boolean;
  has_sprites: boolean;
}

export interface TrajectorySample {
  t_ms: number;
  bbox: NormBoxTuple;
}

export interface TrackBoxItem {
  id: string;
  kind: "face" | "object" | "appearance";
  label: string;
  entity_id: string | null;
  start_ms: number;
  end_ms: number;
  bbox: NormBoxTuple;
  confidence: number | null;
  trajectory: TrajectorySample[];
}

export interface OcrBoxItem {
  id: string;
  text: string;
  kind: string;
  start_ms: number;
  end_ms: number;
  bbox: NormBoxTuple;
  confidence: number | null;
}

export interface SpeakerSpanItem {
  speaker_cluster_id: string;
  display_name: string;
  entity_id: string | null;
  start_ms: number;
  end_ms: number;
  confidence: number | null;
}

export interface TimestampOverlayFrame {
  t_ms: number;
  track_boxes: TrackBoxItem[];
  ocr_boxes: OcrBoxItem[];
  active_speaker: string | NoneOrString;
  active_speakers: SpeakerSpanItem[];
}

type NoneOrString = string | null;

export interface OverlayResponse {
  video_id: string;
  library_id: string;
  t_ms: number | null;
  start_ms: number;
  end_ms: number;
  width: number | null;
  height: number | null;
  fps: number | null;
  track_boxes: TrackBoxItem[];
  ocr_boxes: OcrBoxItem[];
  speakers: SpeakerSpanItem[];
  active_speaker: string | null;
  frames: TimestampOverlayFrame[];
}

export interface EvidenceLineItem {
  timestamp_ms: number;
  end_ms: number;
  modality: string;
  text: string;
  speaker?: string | null;
  bbox?: NormBoxTuple | null;
}

export interface RelatedMomentItem {
  event_id: string;
  video_id: string;
  start_ms: number;
  end_ms: number;
  link_type: string;
  evidence: string;
  snippet: string;
  thumbnail_url: string | null;
}

export interface EventContextResponse {
  event_id: string;
  video_id: string;
  library_id: string;
  start_ms: number;
  end_ms: number;
  thumbnail_url: string | null;
  best_box: NormBoxTuple | null;
  track_boxes: TrackBoxItem[];
  ocr_boxes: OcrBoxItem[];
  evidence_lines: EvidenceLineItem[];
  related_moments: RelatedMomentItem[];
}

export interface TranscriptSegmentItem {
  id: string;
  start_ms: number;
  end_ms: number;
  text: string;
  speaker_label: string | null;
  confidence: number | null;
}

export interface TimelineEventItem {
  id: string;
  event_idx: number | null;
  start_ms: number;
  end_ms: number;
  is_idle: boolean;
  combined_text: string;
  keyframe_url: string | null;
  score: number;
}

export interface VideoTimelineResponse {
  video_id: string;
  library_id: string;
  title: string | null;
  duration_ms: number;
  fps: number | null;
  width: number | null;
  height: number | null;
  proxy_url: string | null;
  sprites_vtt_url: string | null;
  events: TimelineEventItem[];
  transcript_segments: TranscriptSegmentItem[];
  chapters: Array<{ id: string; start_ms: number; end_ms: number; title: string | null; summary: string }>;
  scenes: Array<{ id: string; start_ms: number; end_ms: number; title: string | null; summary: string }>;
}

export interface SpriteCue {
  start_ms: number;
  end_ms: number;
  sheet: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface FeedbackCreateRequest {
  library_id: string;
  video_id?: string | null;
  event_id?: string | null;
  query_text?: string | null;
  action: "approve" | "reject" | "nudge";
  start_ms?: number;
  end_ms?: number;
  nudged_start_ms?: number;
  nudged_end_ms?: number;
  comment?: string;
  modalities?: string[];
  promote_to_eval?: boolean;
}

export interface FeedbackResponse {
  feedback_id: string;
  library_id: string;
  video_id: string | null;
  event_id: string | null;
  action: "approve" | "reject" | "nudge";
  rating: number;
  label: string;
  query_text: string | null;
  span: TimeSpanMs | null;
  promoted_eval_query_id: string | null;
  created_at: string;
}

export interface LibraryStatsResponse {
  library_id: string;
  videos: number;
  events: number;
  faces: number;
  voices: number;
  entities: number;
  jobs: {
    pending: number;
    running: number;
    done: number;
    failed: number;
  };
}

export interface ChunkJobItem {
  id: string;
  video_id: string;
  video_title: string;
  chunk_idx: number;
  stage: string;
  status: string;
  start_ms: number | null;
  end_ms: number | null;
  retries: number;
  error: string | null;
  updated_at: string | null;
}

export interface FaceTrackItem {
  id: string;
  video_id: string;
  video_title: string;
  cluster_id: string;
  name: string | null;
  start_ms: number;
  end_ms: number;
  confidence: number | null;
  bbox: Record<string, number> | null;
}

export interface FaceClusterSummary {
  cluster_id: string;
  name: string | null;
  track_count: number;
  tracks: FaceTrackItem[];
}

export interface LibraryFacesResponse {
  face_id_enabled: boolean;
  unresolved: FaceTrackItem[];
  named: FaceTrackItem[];
  clusters: FaceClusterSummary[];
}

export interface VoiceClusterSummary {
  cluster_id: string;
  display_name: string | null;
  segment_count: number;
  total_ms: number;
}

export interface VoiceSegmentItem {
  id: string;
  video_id: string;
  video_title: string;
  speaker_cluster_id: string;
  display_name: string | null;
  start_ms: number;
  end_ms: number;
  confidence: number | null;
}

export interface LibraryVoicesResponse {
  clusters: VoiceClusterSummary[];
  segments: VoiceSegmentItem[];
}

export interface AgentCitationItem {
  video_id: string;
  start_ms: number;
  end_ms: number;
  timecode: string;
  label: string;
  url: string;
}

export interface AgentStepItem {
  step: number;
  thought: string;
  tool: string;
  arguments: Record<string, unknown>;
  observation: Record<string, unknown>;
}

export interface AgentQueryResponse {
  answer: string;
  citations: AgentCitationItem[];
  steps: AgentStepItem[];
  iterations: number;
  model: string;
  visual_confirmed: boolean;
}

export interface SystemInfoResponse {
  profile_path: string;
  storage_backend: string;
  qdrant_url: string;
  manifest: Record<string, unknown>;
  profile_data: Record<string, unknown>;
}
