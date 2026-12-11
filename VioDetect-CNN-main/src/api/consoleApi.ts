import { CONFIG } from "@/config/env";
import type { Incident, JobSummary, Mode, SimVideo, SystemStatus, TimingStats } from "@/types/console";
import type { NotificationSettings } from "@/types";
import type { LiveResult } from "@/lib/live";

/** Absolute URL for a backend path such as "/history/3/video". */
export function apiUrl(path: string): string {
  return `${CONFIG.API_BASE_URL}${path}`;
}

async function getJson<T>(path: string): Promise<T> {
  const r = await fetch(apiUrl(path));
  if (!r.ok) {
    let msg = `${r.status}`;
    try {
      msg = (await r.json()).error || msg;
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export interface AnalyzeAccepted {
  job_id: string;
  status: string;
  mode: Mode;
  position_in_queue: number | null;
}

/** A live tick's answer: ``result`` when ok; else ``busy`` (409 reason) or only ``error``. */
export interface LiveAnswer {
  ok: boolean;
  result?: LiveResult;
  busy?: string | null;
  error?: string;
}

export const consoleApi = {
  status: () => getJson<SystemStatus>("/api/v3/status"),
  jobs: (limit = 20) => getJson<JobSummary[]>(`/api/v3/jobs?limit=${limit}`),
  job: (id: string) => getJson<JobSummary & { result?: unknown }>(`/api/v3/jobs/${encodeURIComponent(id)}`),
  timing: () => getJson<TimingStats>("/api/v3/timing"),
  incidents: () => getJson<Incident[]>("/history"),
  incident: (id: number) => getJson<Incident>(`/history/${id}`),

  settings: () => getJson<NotificationSettings>("/settings"),

  async saveSettings(s: NotificationSettings): Promise<void> {
    const r = await fetch(apiUrl("/settings"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(s),
    });
    if (!r.ok) throw new Error(`Saving failed (${r.status})`);
  },

  async deleteIncident(id: number): Promise<{ deleted_files: { videos: number; snapshots: number } }> {
    const r = await fetch(apiUrl(`/history/${id}`), { method: "DELETE" });
    if (!r.ok) throw new Error(`Delete failed (${r.status})`);
    return r.json();
  },

  async analyze(file: File, mode: Mode): Promise<AnalyzeAccepted> {
    const form = new FormData();
    form.append("file", file);
    form.append("mode", mode);
    const r = await fetch(apiUrl("/api/v3/analyze"), { method: "POST", body: form });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.error || `Upload failed (${r.status})`);
    return body as AnalyzeAccepted;
  },

  /** 9.4: Anomaly_Test videos for the simulated feed (no paths). */
  simVideos: () => getJson<SimVideo[]>("/api/v3/live/sim/videos"),
  simVideoUrl: (id: string) => apiUrl(`/api/v3/live/sim/videos/${encodeURIComponent(id)}`),

  /** One live tick. 409 = busy (uploads first; never queued): returned, not thrown. */
  async liveAnalyze(form: FormData): Promise<LiveAnswer> {
    const r = await fetch(apiUrl("/api/v3/live/analyze"), { method: "POST", body: form });
    const body = await r.json().catch(() => ({}));
    if (r.ok) return { ok: true, result: body as LiveResult };
    return { ok: false, busy: r.status === 409 ? body.busy ?? "gpu_busy" : null, error: body.error || `Live analysis failed (${r.status})` };
  },
};
