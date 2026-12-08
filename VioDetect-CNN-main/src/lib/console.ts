// Phase 8 console helpers: formatting, severity colours, per-mode facts. Pure functions (unit-tested).
import type { Mode, Severity, SystemStatus } from "@/types/console";

// ---------------------------------------------------------------------------------------------- time
const pad = (n: number) => String(n).padStart(2, "0");

/** Parts of a date in a time zone (default: the browser's). */
function parts(d: Date, timeZone?: string) {
  const f = new Intl.DateTimeFormat("en-GB", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hourCycle: "h23",
  });
  const o: Record<string, string> = {};
  for (const p of f.formatToParts(d)) o[p.type] = p.value;
  return o;
}

/** Short zone name, e.g. "IST" (en-IN) or "GMT+5:30" when the browser has no abbreviation. */
export function zoneName(d: Date = new Date(), timeZone?: string, locale?: string): string {
  const p = new Intl.DateTimeFormat(locale ?? "en-IN", { timeZone, timeZoneName: "short" })
    .formatToParts(d)
    .find((x) => x.type === "timeZoneName");
  return p?.value ?? "";
}

/** "2026-12-06 21:45" in local time (UTC ISO input from the API). Empty string when missing. */
export function formatLocal(isoUtc: string | null | undefined, opts: { seconds?: boolean; timeZone?: string } = {}) {
  if (!isoUtc) return "";
  const d = new Date(isoUtc);
  if (Number.isNaN(d.getTime())) return "";
  const o = parts(d, opts.timeZone);
  return `${o.year}-${o.month}-${o.day} ${o.hour}:${o.minute}${opts.seconds ? `:${o.second}` : ""}`;
}

/** Video position in seconds -> "00:43" (or "1:02:03" past an hour). */
export function formatClock(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "--:--";
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  return h ? `${h}:${pad(m)}:${pad(s % 60)}` : `${pad(m)}:${pad(s % 60)}`;
}

export const pct = (p: number | null | undefined, digits = 0) =>
  p == null || !Number.isFinite(p) ? "—" : `${(p * 100).toFixed(digits)}%`;

// ---------------------------------------------------------------------------------------------- severity
/** CSS variables (8.6): the shade follows the theme (src/index.css); the hue is red / amber / green in both. */
export const SEVERITY_COLOR: Record<Severity, string> = {
  CRITICAL: "var(--cc-red)",
  REVIEW: "var(--cc-amber)",
  CLEAR: "var(--cc-green)",
};

/** Approved 2026-12-06. The backend computes severity (incident_service.severity); this is the legend text. */
export const SEVERITY_MEANING: Record<Severity, string> = {
  CRITICAL: "flagged violent / crime",
  REVIEW: "not flagged, but a crime class ranks first",
  CLEAR: "no crime class ranks first",
};

// ---------------------------------------------------------------------------------------------- per mode
/**
 * Held-out test results per mode, as counts, so every percentage is computed here and never typed by hand.
 * Source: docs/v3_phase7_backend.md, section 7.3, table "Anomaly_Test, scored once after the choice" (UCF-Crime:
 * 140 anomalous + 150 normal videos), at the chosen recall-0.95 validation operating point.
 * fast: recall 129/140 = 0.921, false alarms 15/150 = 10.0%; accurate: 131/140 = 0.936, 10/150 = 6.7%.
 */
export const MODE_TEST_RESULTS: Record<Mode, { caught: number; anomalous: number; falseAlarms: number; normal: number }> = {
  fast: { caught: 129, anomalous: 140, falseAlarms: 15, normal: 150 },
  accurate: { caught: 131, anomalous: 140, falseAlarms: 10, normal: 150 },
};

export function modeTestSummary(mode: Mode) {
  const r = MODE_TEST_RESULTS[mode];
  return { recall: r.caught / r.anomalous, falseAlarmRate: r.falseAlarms / r.normal };
}

export const MODE_LABEL: Record<Mode, string> = { fast: "FAST", accurate: "ACCURATE" };
/** Sentence-case mode name for running text (8.6). */
export const MODE_NAME: Record<Mode, string> = { fast: "Fast", accurate: "Accurate" };

/** The alert/flag threshold of a mode, from the live status (bundle manifest). Never hard-coded. */
export function thresholdFor(status: SystemStatus | undefined, mode: Mode): number | undefined {
  return status?.modes?.[mode]?.binary_threshold;
}

export const fmtThreshold = (t: number | undefined) => (t == null ? "—" : t.toFixed(2));

// ---------------------------------------------------------------------------------------------- status bar
export type Tone = "ok" | "warn" | "off";

export interface ChannelBadge {
  label: string;
  tone: Tone;
}

/** Status-bar text for the alert channels: yes/no facts only, never addresses, ids or secrets. */
export function channelBadges(s: SystemStatus): ChannelBadge[] {
  const a = s.alerts;
  if (!a.server_alerts_enabled) return [{ label: "PAUSED ON SERVER (VIODETECT_ALERTS=0)", tone: "warn" }];
  const one = (name: string, c: SystemStatus["alerts"]["channels"]["telegram"], noCred: string): ChannelBadge => {
    if (!c.enabled) return { label: `${name} OFF`, tone: "off" };
    if (!c.destination_set) return { label: `${name} ON · NO DESTINATION`, tone: "warn" };
    if (!c.credentials_set) return { label: `${name} ON · ${noCred}`, tone: "warn" };
    return { label: `${name} ON`, tone: "ok" };
  };
  return [
    one("TELEGRAM", a.channels.telegram, "NO BOT TOKEN"),
    one("EMAIL", a.channels.email, "NO SMTP CREDENTIALS"),
    a.channels.browser.enabled ? { label: "BROWSER ON", tone: "ok" } : { label: "BROWSER OFF", tone: "off" },
  ];
}

export function queueText(s: SystemStatus): string {
  const { queued, running } = s.queue;
  if (!running && !queued) return "idle";
  const parts: string[] = [];
  if (running) parts.push(`running ${MODE_LABEL[running.mode]} ${pct(running.progress)}`);
  if (queued) parts.push(`${queued} waiting`);
  return parts.join(" · ");
}

// ---------------------------------------------------------------------------------------------- GPU (8.5)
const mb = (n: number) => n.toLocaleString("en-US");

/** "models 1,029 MB · GPU 2,048 / 2,048 MB": model memory beside the whole card, so a full card isn't read as a leak. */
export function gpuText(gpu: SystemStatus["gpu"]): string | null {
  if (!gpu) return null;
  const card = `GPU ${mb(gpu.used_mb)} / ${mb(gpu.total_mb)} MB`;
  return gpu.models_mb != null ? `models ${mb(gpu.models_mb)} MB · ${card}` : card;
}

/** Status-bar chip (8.6): the whole card only, "GPU 1,609 / 2,048 MB"; model memory is in the tooltip and details. */
export function gpuCardText(gpu: SystemStatus["gpu"]): string | null {
  return gpu ? `GPU ${mb(gpu.used_mb)} / ${mb(gpu.total_mb)} MB` : null;
}

/** Alerts chip (8.6): channels that will send (✓) and channels that are on but can't send (⚠). */
export function alertSummary(s: SystemStatus): { ok: number; warn: number; paused: boolean } {
  if (!s.alerts.server_alerts_enabled) return { ok: 0, warn: 0, paused: true };
  const b = channelBadges(s);
  return { ok: b.filter((x) => x.tone === "ok").length, warn: b.filter((x) => x.tone === "warn").length, paused: false };
}

/** Accurate-mode badge text and the Analyze Footage note, from its idle-unload state. */
export function accurateState(m: SystemStatus["modes"]["accurate"]): { badge: string; note: string | null; title: string } {
  const idle = m?.idle_unload_min;
  const rule = idle == null ? "" : idle > 0 ? `Unloads after ${idle} min without an accurate job.` : "Never unloaded (idle unload off).";
  if (m?.loaded) {
    const left = m.unload_in_s != null && idle ? ` · idle unload in ${Math.max(1, Math.ceil(m.unload_in_s / 60))} min` : "";
    return { badge: `ACCURATE loaded${left}`, note: null, title: rule };
  }
  if (m?.unloaded_at)
    return {
      badge: "ACCURATE unloaded (idle) · next run loads it first",
      note: `Unloaded after ${idle} min idle to free GPU memory: the next accurate run loads the model again first.`,
      title: `${rule} Unloaded at ${m.unloaded_at}.`,
    };
  return { badge: "ACCURATE loads on first use", note: "Not loaded yet: the next accurate run also loads the model.", title: rule };
}
