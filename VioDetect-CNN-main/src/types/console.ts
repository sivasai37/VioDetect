// Phase 8 console: shapes returned by the v3 backend (backend/routes/v3_routes.py, history_routes.py).

export type Mode = "fast" | "accurate";
export type Severity = "CRITICAL" | "REVIEW" | "CLEAR";
export type DecisionTier = "class" | "group" | "uncertain" | "top3_only";

export interface ModeStatus {
  loaded: boolean;
  idle_unload_min?: number; // accurate only (8.5): unloaded after this many idle minutes, 0 = never
  unload_in_s?: number; // accurate, while loaded: seconds until the idle unload
  unloaded_at?: string; // accurate: local server time it was unloaded for being idle
  model?: string;
  segments?: number;
  decision?: string;
  binary_threshold?: number; // read from the bundle manifest, also when the mode is not loaded yet
  load_s?: number;
  warmup_s?: number;
}

export interface ChannelStatus {
  enabled: boolean;
  destination_set: boolean;
  credentials_set: boolean;
  missing_env: string[];
  will_send: boolean;
}

export interface RunningJob {
  id: string;
  filename: string;
  mode: Mode;
  stage: string | null;
  progress: number;
  started_at: string | null;
}

export interface SystemStatus {
  online: boolean;
  server_time_utc: string;
  device: string;
  /** used_mb = whole card (CUDA runtime + libraries + models); models_mb = model memory only (8.5). */
  gpu: { used_mb: number; total_mb: number; models_mb?: number | null } | null;
  modes: Partial<Record<Mode, ModeStatus>>;
  queue: { queued: number; running: RunningJob | null };
  alerts: {
    server_alerts_enabled: boolean;
    cooldown_s: number;
    settings_threshold: number | null;
    channels: {
      telegram: ChannelStatus;
      email: ChannelStatus;
      browser: { enabled: boolean };
    };
  };
  upload: { max_mb: number; allowed_extensions: string[] };
  /** 9.2: live facts (absent if the server has no live service). */
  live?: LiveStatus | null;
}

export interface LiveStatus {
  busy: "upload_running" | "upload_waiting" | null;
  threshold: number | null;
  threshold_fitted: boolean;
  threshold_source: string | null;
  mode: "fast";
  cooldown_s: number;
}

/** GET /api/v3/live/sim/videos (9.3). */
export interface SimVideo {
  id: string;
  class: string;
  name: string;
  duration_s: number | null;
  size_mb?: number | null;
}

export type JobStatus = "queued" | "running" | "done" | "failed";

export interface JobSummary {
  id: string;
  filename: string;
  mode: Mode;
  status: JobStatus;
  stage: string | null;
  progress: number;
  error: string | null;
  detection_id: number | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  position_in_queue: number | null;
}

export interface ClassProb {
  class: string;
  p: number;
}

export interface TimelineSegment {
  segment: number;
  score: number;
  t_start: number;
  t_end: number;
}

export interface Incident {
  id: number;
  filename: string;
  primary_prediction: string;
  detected_category: string;
  confidence_score: number;
  timestamp: string;
  timestamp_utc: string | null;
  mode: Mode | null;
  model_version: string | null;
  decision_tier: DecisionTier | null;
  group_label: string | null;
  duration_s: number | null;
  processing_s: number | null;
  legacy: boolean;
  severity: Severity;
  top3: ClassProb[] | null;
  timeline: TimelineSegment[] | null;
  video_url: string | null;
  snapshot_url: string | null;
  ground_truth?: { class: string; split: string; video_id: string } | null;
  /** GET /history/<id> only: answer details from the job record (since 8.3); null if not recorded. */
  details?: IncidentDetails | null;
}

export interface IncidentDetails {
  binary?: { p_anomalous: number; violent: boolean; threshold: number } | null;
  decision?: { tier: DecisionTier; label: string | null; confidence: number | null } | null;
  groups?: Record<string, number> | null;
  peak?: TimelineSegment | null;
  video?: { duration_s: number | null; fps: number | null; frames: number | null } | null;
  snapshot?: { frame?: number; t?: number | null } | null;
  model?: { name?: string } | null;
  model_loaded_in_job?: boolean;
  timing_s?: Record<string, number | boolean> | null;
  /** 9.2: live tick incidents (camera or simulated feed). */
  live?: { source?: string; kind?: "webcam" | "sim"; simulated?: boolean; window_s?: number; threshold_source?: string } | null;
}

export interface TimingSummary {
  n: number;
  median_s: number | null;
  min_s: number | null;
  max_s: number | null;
}

/** GET /api/v3/timing: measured server time per mode from the records (backend/services/timing_service.py). */
export type TimingStats = Record<Mode, { warm: TimingSummary; cold: TimingSummary; unknown: { n: number } }> & {
  warmup_fix_utc: string;
};
