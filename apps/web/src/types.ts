export type PageId =
  | "search"
  | "player"
  | "ask"
  | "ingest"
  | "library"
  | "entities"
  | "editor"
  | "settings";

export interface VideoSummary {
  id: string;
  title: string;
  content_hash: string;
  duration_ms: number;
  status: string;
  domain: string;
  has_video: boolean;
  has_audio: boolean;
}

export interface NormBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface NamedEntityBox {
  entity_id: string | null;
  track_id: string;
  name: string | null;
  label: string;
  box: NormBox;
  confidence: number;
  color: string;
  frame_ms?: number;
}

export interface SearchHit {
  video_id: string;
  event_id: string | null;
  start_ms: number;
  end_ms: number;
  best_frame_ms: number | null;
  score: number;
  snippet: string;
  matched_modalities: string[];
  entity_boxes: NamedEntityBox[];
  speakers: string[];
}

export interface SearchResponse {
  query: string;
  route_kind: string;
  coverage_status: string;
  answer_status: string;
  exact_count: number | null;
  total: number;
  latency_ms: number;
  hits: SearchHit[];
}

export interface EntityItem {
  id: string;
  name: string;
  entity_type: string;
  color: string;
  is_named: boolean;
  track_points: number;
}

export interface TranscriptLine {
  id: string;
  start_ms: number;
  end_ms: number;
  speaker_id: string | null;
  speaker_name: string | null;
  color: string;
  language: string;
  text: string;
}

export interface RuntimeSettings {
  ami_profile: string;
  available_profiles: string[];
  vllm_base_url: string;
  vllm_model: string;
  has_vllm_api_key: boolean;
  embedding_model: string;
  embedding_dim: number;
  embedding_dtype: string;
  asr_model: string;
  enable_tamil_indic_router: boolean;
  enable_entity_tracking: boolean;
  enable_diarization: boolean;
  enable_ocr: boolean;
}
