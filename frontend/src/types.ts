export interface FusionEvent {
  event_id: string;
  latitude: number;
  longitude: number;
  event_start: string;
  event_end: string;
  n_detections: number;
  max_frp: number;
  mean_frp: number;
  region: string;
  duration_days: number;
  provenance: string;
  linked_place: string | null;
  linked_place_type: string | null;
  linked_place_distance_km: number | null;
  label_is_wildfire: boolean;
  text_probability: number | null;
  spatial_compatibility: number | null;
  temporal_compatibility: number | null;
  source_count: number | null;
  data_quality_score: number | null;
  vision_probability: number | null;
  vision_probability_clear: number | null;
  vision_uncertain: boolean;
  vision_model_architecture: string;
  learned_score?: number;
}

export interface EventListResponse {
  mode: string;
  count: number;
  events: FusionEvent[];
}

export interface EventExplanation {
  event_id: string;
  evidence: {
    vision_probability: number | null;
    text_probability: number | null;
    spatial_compatibility: number | null;
    temporal_compatibility: number | null;
    data_quality: number | null;
  };
  baseline_confidence: number;
  learned_confidence: number | null;
  final_confidence: number;
  note: string;
}

export interface RelatedPost {
  event_id: string;
  post_id: string;
  text: string;
  label: string;
  kind: string;
  is_true_corroboration: boolean;
  place_mentioned: string | null;
  created_at: string;
  provenance: string;
  spatial_compatibility?: number;
  temporal_compatibility?: number;
  nlp_predicted_label?: string;
}

export interface EventDetailResponse {
  mode: string;
  event: FusionEvent;
  explanation: EventExplanation;
  related_posts: RelatedPost[];
}

export interface TextPredictionResponse {
  mode: string;
  text: string;
  predicted_label: string;
  label_probabilities: Record<string, number>;
  relevance_probability: number;
  extracted_locations: {
    raw_text: string;
    place_type: string;
    latitude: number | null;
    longitude: number | null;
    geocode_confidence: number;
  }[];
}

export interface MlflowRunMetrics {
  run_id: string;
  run_name: string;
  start_time: number;
  params: Record<string, string>;
  metrics: Record<string, number>;
}

export interface ModelPerformanceResponse {
  mode: string;
  vision: MlflowRunMetrics | null;
  nlp: MlflowRunMetrics | null;
  fusion: MlflowRunMetrics | null;
}

export interface AblationRow {
  experiment: string;
  n_features: number;
  roc_auc: number;
  pr_auc: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
  subset: string;
}

export interface AblationResponse {
  mode: string;
  results: AblationRow[];
}

export interface DataQualityResponse {
  mode: string;
  vision_quality: Record<string, unknown>;
  vision_leakage_audit: Record<string, unknown>;
}

export interface MlflowRun {
  experiment_name: string;
  run_id: string;
  run_name: string;
  status: string;
  start_time: number;
  metrics: Record<string, number>;
  params: Record<string, string>;
}
