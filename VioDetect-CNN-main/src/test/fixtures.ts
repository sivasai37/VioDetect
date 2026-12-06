import { vi } from "vitest";
import type { Incident, SystemStatus, TimingStats } from "@/types/console";

export function makeStatus(over: Partial<SystemStatus> = {}): SystemStatus {
  return {
    online: true,
    server_time_utc: "2026-12-06T16:15:00Z",
    device: "cuda",
    gpu: { used_mb: 1037, total_mb: 2048 },
    modes: {
      fast: { loaded: true, model: "app_fast_t2_siglip", segments: 16, binary_threshold: 0.7067299021715536 },
      accurate: { loaded: false, model: "app_q2_mil_so400m", segments: 8, binary_threshold: 0.7530199767111578 },
    },
    queue: { queued: 0, running: null },
    alerts: {
      server_alerts_enabled: true,
      cooldown_s: 60,
      settings_threshold: 0.6,
      channels: {
        telegram: { enabled: true, destination_set: true, credentials_set: true, missing_env: [], will_send: true },
        email: {
          enabled: true,
          destination_set: true,
          credentials_set: false,
          missing_env: ["SMTP_USERNAME", "SMTP_PASSWORD"],
          will_send: false,
        },
        browser: { enabled: true },
      },
    },
    upload: { max_mb: 500, allowed_extensions: [".mp4"] },
    ...over,
  };
}

type Handler = (url: string, init?: RequestInit) => unknown | Promise<unknown>;

/** Replace global fetch: ``routes`` maps a path prefix (after the API base) to a JSON body or a handler. */
export function mockFetch(routes: Record<string, unknown | Handler>, fail = false) {
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    if (fail) throw new TypeError("Failed to fetch");
    const url = String(input).replace(/^https?:\/\/[^/]+/, "");
    const key = Object.keys(routes)
      .sort((a, b) => b.length - a.length)
      .find((k) => url.startsWith(k));
    if (!key) return new Response(JSON.stringify({ error: "not mocked" }), { status: 404 });
    const v = routes[key];
    const body = typeof v === "function" ? await (v as Handler)(url, init) : v;
    if (body instanceof Response) return body;
    return new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}


export function makeIncident(over: Partial<Incident> = {}): Incident {
  return {
    id: 59,
    filename: "Robbery102_x264.mp4",
    primary_prediction: "Violent",
    detected_category: "Stealing",
    confidence_score: 0.66,
    timestamp: "2026-12-06 13:58:43",
    timestamp_utc: "2026-12-06T13:58:43Z",
    mode: "accurate",
    model_version: "app_q2_mil_so400m@19d90f3",
    decision_tier: "class",
    group_label: null,
    duration_s: 61,
    processing_s: 207.197,
    legacy: false,
    severity: "CRITICAL",
    top3: [
      { class: "Stealing", p: 0.66 },
      { class: "Assault", p: 0.05 },
      { class: "Abuse", p: 0.05 },
    ],
    timeline: [
      { segment: 0, score: 0.074, t_start: 2, t_end: 4 },
      { segment: 1, score: 0.997, t_start: 42, t_end: 44 },
      { segment: 2, score: 0.658, t_start: 57, t_end: 59 },
    ],
    video_url: "/history/59/video",
    snapshot_url: "/history/59/snapshot",
    ...over,
  };
}

export const legacyIncident = (id = 54): Incident =>
  makeIncident({
    id,
    filename: "Live Webcam Frame",
    primary_prediction: "Non-Violent",
    detected_category: "NormalVideos",
    confidence_score: 0.65,
    mode: null,
    model_version: null,
    decision_tier: null,
    legacy: true,
    severity: "CLEAR",
    top3: null,
    timeline: null,
    video_url: null,
    snapshot_url: null,
  });

const empty = { n: 0, median_s: null, min_s: null, max_s: null };

/** Real runs on the Phase 7 database copies (11.255 / 14.704 / 15.774 warm; 47.825 pre-warm-up; 2 accurate). */
export function makeTiming(): TimingStats {
  return {
    fast: {
      warm: { n: 3, median_s: 14.704, min_s: 11.255, max_s: 15.774 },
      cold: { n: 1, median_s: 47.825, min_s: 47.825, max_s: 47.825 },
      unknown: { n: 0 },
    },
    accurate: { warm: empty, cold: empty, unknown: { n: 2 } },
    warmup_fix_utc: "2026-12-06T13:55:00Z",
  };
}
