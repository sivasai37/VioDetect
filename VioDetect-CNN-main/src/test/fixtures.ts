import { vi } from "vitest";
import type { SystemStatus } from "@/types/console";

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
