// Phase 9.4: Live Camera logic without the browser camera (unit-tested). docs/v3_phase9_live_plan.md.

/** Capture settings: the backend and the live threshold fit (9.4b) assume exactly these. */
export const CAPTURE_FPS = 8;
export const FRAME_W = 320;
export const FRAME_H = 240;
export const JPEG_QUALITY = 0.85;
export const WINDOW_MS = 16_000;
/** A tick waits until the buffer holds (almost) a full 16-s window, the setting the threshold was fitted on. */
export const FULL_WINDOW_MS = 15_500;
/** Backend minimum (live_frames.check_blobs): at least 16 frames spanning at least 4 s. */
export const MIN_FRAMES = 16;
export const MIN_SPAN_MS = 4_000;
export const MAX_FRAMES = 160;
/**
 * 9.5: a tick is sent only from a healthy buffer: at least 100 frames per 16 s (6.25 fps; full rate is 8 fps =
 * about 128). Hidden browser tabs throttle the capture timer to about 1 fps (17 frames per tick were seen in 9.5);
 * the threshold was fitted on 8-fps windows only.
 */
export const MIN_TICK_FRAMES = 100;
export const HISTORY = 40;

/** Minimum time from one tick's start to the next (decision 1). 0 = back-to-back. */
export const INTERVALS = [
  { ms: 15_000, label: "15 s (default)" },
  { ms: 10_000, label: "10 s" },
  { ms: 0, label: "back-to-back" },
] as const;

/** Same rule as backend/services/live_service.py SOURCE_RE. */
export const SOURCE_RE = /^[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}$/;

export const HONEST_NOTE = "Live mode is less validated than uploads; false alarms depend strongly on the scene.";

export interface Frame {
  blob: Blob;
  t: number; // capture time, ms since the epoch
}

/** The last 16 s of JPEG frames, in page memory only (privacy: dropped as they age out, on Stop, on leaving). */
export class RingBuffer {
  private frames: Frame[] = [];
  constructor(private windowMs = WINDOW_MS) {}

  /** Keeps capture order even if JPEG encodes finish out of order. */
  push(f: Frame): void {
    let i = this.frames.length;
    while (i > 0 && this.frames[i - 1].t > f.t) i--;
    this.frames.splice(i, 0, f);
    this.prune(this.frames[this.frames.length - 1].t);
  }

  prune(now: number): void {
    const from = now - this.windowMs;
    let i = 0;
    while (i < this.frames.length && this.frames[i].t < from) i++;
    if (i) this.frames.splice(0, i);
    if (this.frames.length > MAX_FRAMES) this.frames.splice(0, this.frames.length - MAX_FRAMES);
  }

  clear(): void {
    this.frames = [];
  }

  get size(): number {
    return this.frames.length;
  }

  get spanMs(): number {
    return this.frames.length > 1 ? this.frames[this.frames.length - 1].t - this.frames[0].t : 0;
  }

  get bytes(): number {
    return this.frames.reduce((s, f) => s + f.blob.size, 0);
  }

  /** A copy of the current window (the buffer keeps filling while a tick is analysed). */
  snapshot(): Frame[] {
    return this.frames.slice();
  }
}

/** Enough frames for the backend at all. */
export function windowUsable(frames: Frame[]): boolean {
  return frames.length >= MIN_FRAMES && frames[frames.length - 1].t - frames[0].t >= MIN_SPAN_MS;
}

/**
 * 9.5: enough frames for a fair tick: at least MIN_TICK_FRAMES per 16 s of window, pro rata for a shorter window (a
 * short test video's last window at full rate still counts).
 */
export function windowHealthy(frames: Frame[]): boolean {
  if (!windowUsable(frames)) return false;
  const span = frames[frames.length - 1].t - frames[0].t;
  return frames.length >= MIN_TICK_FRAMES * Math.min(1, span / WINDOW_MS);
}

export const HIDDEN_TEXT = "Monitoring paused: tab is hidden";
export const lowFpsText = (frames: number, spanS: number) =>
  `Low frame rate: ${frames} frames in ${spanS.toFixed(1)} s (needs at least ${MIN_TICK_FRAMES} per 16 s); tick not sent.`;

/**
 * Cadence (decision 1): a new tick starts only when the previous one has finished AND the minimum interval has
 * passed since it started, and only on a (nearly) full 16-s window. Returns ms to wait; 0 = start now.
 */
export function msUntilNextTick(o: {
  now: number;
  lastStart: number | null;
  intervalMs: number;
  inFlight: boolean;
  bufferSpanMs: number;
}): number | null {
  if (o.inFlight) return null;
  const fill = Math.max(0, FULL_WINDOW_MS - o.bufferSpanMs);
  const gap = o.lastStart == null ? 0 : Math.max(0, o.lastStart + o.intervalMs - o.now);
  return Math.max(fill, gap);
}

export function liveForm(frames: Frame[], source: string, kind: "webcam" | "sim", simVideoId?: string): FormData {
  const form = new FormData();
  frames.forEach((f, i) => form.append("frames", f.blob, `f${i}.jpg`));
  form.append("timestamps", JSON.stringify(frames.map((f) => Math.round(f.t))));
  form.append("source", source);
  form.append("kind", kind);
  if (kind === "sim" && simVideoId) form.append("sim_video_id", simVideoId);
  return form;
}

/** POST /api/v3/live/analyze answer (backend/services/live_service.py). */
export interface LiveResult {
  source: string;
  kind: "webcam" | "sim";
  simulated: boolean;
  p_anomalous: number;
  threshold: number;
  threshold_fitted: boolean;
  threshold_source: string;
  flagged: boolean;
  top3: { class: string; p: number }[];
  timeline: { segment: number; score: number; t_start?: number; t_end?: number }[];
  peak: { segment: number; score: number; t_start?: number; t_end?: number } | null;
  window_s: number | null;
  frames: number;
  timing_s: { decode: number; features: number; head: number; total: number } | null;
  incident: "created" | "cooldown" | null;
  incident_id: number | null;
}

/** One finished tick, as kept in the page's history (p chart, latency). */
export interface Tick {
  at: number; // result time, ms
  p: number;
  threshold: number;
  flagged: boolean;
  captureToResultS: number; // newest captured frame -> result on screen
  frames: number; // frames the server analysed in this tick (9.5)
  windowS: number | null;
  serverS: number | null;
  incident: LiveResult["incident"];
  incidentId: number | null;
}

export function tickFrom(r: LiveResult, newestFrameT: number, now: number): Tick {
  return {
    at: now,
    p: r.p_anomalous,
    threshold: r.threshold,
    flagged: r.flagged,
    captureToResultS: (now - newestFrameT) / 1000,
    frames: r.frames,
    windowS: r.window_s,
    serverS: r.timing_s?.total ?? null,
    incident: r.incident,
    incidentId: r.incident_id,
  };
}

export function median(v: number[]): number | null {
  if (!v.length) return null;
  const s = [...v].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Busy texts for a 409 (uploads first: live never queues). */
export const BUSY_TEXT: Record<string, string> = {
  upload_running: "An upload analysis is running; live analysis is paused.",
  upload_waiting: "Upload analyses are waiting; live analysis is paused.",
  gpu_busy: "The GPU is busy with another analysis.",
};

/** SVG polyline points for the p chart: x across the slots, y = 1 - p. */
export function chartPoints(ps: number[], width: number, height: number, slots = HISTORY): string {
  const step = slots > 1 ? width / (slots - 1) : 0;
  const x0 = width - step * (ps.length - 1);
  return ps.map((p, i) => `${(x0 + i * step).toFixed(1)},${((1 - p) * height).toFixed(1)}`).join(" ");
}
