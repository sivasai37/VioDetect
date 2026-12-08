// How an incident row is worded on every console page (Wall tiles, feed, Log, Detail). Pure, unit-tested.
import type { Incident, TimelineSegment } from "@/types/console";

const NORMAL = "NormalVideos";

/** Display id. Ids are the database ids, zero-padded: SRC-0059. */
export const srcId = (id: number) => `SRC-${String(id).padStart(4, "0")}`;

/** The answer in words, by mode and decision tier. */
export function answerLabel(inc: Incident): string {
  if (inc.legacy) return inc.detected_category === NORMAL ? "Normal" : inc.detected_category;
  if (inc.mode === "fast") {
    if (inc.primary_prediction === "Violent") return "Suspicious activity";
    // 8.6: the stored confidence of a not-flagged fast run is 1 - p; show p itself, never "Not flagged 51%"
    return `Not flagged · p = ${(1 - inc.confidence_score).toFixed(2)}`;
  }
  switch (inc.decision_tier) {
    case "class":
      return inc.detected_category === NORMAL ? "Normal" : inc.detected_category;
    case "group":
      return `Group: ${inc.group_label ?? "?"}`;
    case "uncertain":
      return uncertainLabel(inc);
    default:
      return inc.detected_category;
  }
}

/** Decision 2026-12-06: an uncertain answer always reads "Uncertain · most likely <top-1> (<p>%)". */
export function uncertainLabel(inc: Incident): string {
  const top = inc.top3?.[0] ?? { class: inc.detected_category, p: inc.confidence_score };
  return `Uncertain · most likely ${top.class} (${Math.round(top.p * 100)}%)`;
}

/** The confidence shown next to the answer, or null when the label already carries it (uncertain). */
export function answerConfidence(inc: Incident): number | null {
  if (!inc.legacy && inc.mode === "accurate" && inc.decision_tier === "uncertain") return null;
  if (!inc.legacy && inc.mode === "fast" && inc.primary_prediction !== "Violent") return null;   // p is in the label
  return inc.confidence_score;
}

/** p of the violent/crime flag and its threshold, when known. Fast rows store it (or 1 - p) as confidence. */
export function flagProbability(inc: Incident): { p: number; threshold: number | null } | null {
  const b = inc.details?.binary;
  if (b) return { p: b.p_anomalous, threshold: b.threshold };
  if (!inc.legacy && inc.mode === "fast") {
    return { p: inc.primary_prediction === "Violent" ? inc.confidence_score : 1 - inc.confidence_score, threshold: null };
  }
  return null;
}

/** Fixed groups of the accurate head (backend/training/v3/head/groups.py). */
export const GROUP_MEMBERS: Record<string, string[]> = {
  Theft: ["Stealing", "Shoplifting", "Burglary", "Robbery"],
  Violence: ["Fighting", "Assault", "Abuse"],
  Fire: ["Arson", "Explosion"],
};

export function answerType(inc: Incident): string {
  if (inc.legacy) return "—";
  if (inc.mode === "fast") return "top-3 only";
  return inc.decision_tier ?? "—";
}

/** Highest-scoring timeline segment (the peak), or null without a timeline. */
export function peakOf(timeline: TimelineSegment[] | null | undefined): TimelineSegment | null {
  if (!timeline?.length) return null;
  return timeline.reduce((best, s) => (s.score > best.score ? s : best), timeline[0]);
}

/** Videos shorter than this get timeline times with one decimal (a 4 s video has 16 segments of 0.25 s). */
export const SHORT_VIDEO_S = 20;

/** Time formatter for a timeline: mm:ss, or seconds with one decimal ("1.5 s") for videos under 20 s. */
export function timelineClock(segments: TimelineSegment[], duration?: number | null): (t: number) => string {
  const end = duration ?? (segments.length ? segments[segments.length - 1].t_end : null);
  if (end != null && end < SHORT_VIDEO_S) return (t) => `${t.toFixed(1)} s`;
  return (t) => {
    const s = Math.floor(t);
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  };
}

/**
 * Labels under the timeline bars (8.5 fix: a 4 s video showed "00:00 00:00 00:01 00:01").
 * The peak always gets its time and a ▲. Other bars: every 2nd bar when there are more than 10, and a
 * label is left blank when it would repeat the previous label shown.
 */
export function timelineLabels(segments: TimelineSegment[], duration?: number | null): string[] {
  const fmt = timelineClock(segments, duration);
  const peak = peakOf(segments);
  const every = segments.length > 10 ? 2 : 1;
  let last = "";
  return segments.map((s, i) => {
    const text = fmt(s.t_start);
    if (s === peak) {
      last = text;
      return `${text} ▲`;
    }
    if (i % every !== 0 || text === last) return "";
    last = text;
    return text.replace(/ s$/, "");          // bars are narrow: "1.5", the unit is in the heading
  });
}

/**
 * Whether the browser can show the stored video. A codec the browser can't decode either fires an
 * error (code 3 decode / 4 not supported) or loads with no picture (videoWidth 0, e.g. HEVC in Chrome).
 */
export function videoPlayable(ev: { type: "error" } | { type: "loadedmetadata"; videoWidth: number }): boolean {
  return ev.type === "loadedmetadata" && ev.videoWidth > 0;
}

/** Wall and feed show v3 analyses only; legacy CNN rows are listed in the Incident Log. */
export const v3Only = (rows: Incident[] | undefined) => (rows ?? []).filter((r) => !r.legacy);

/** Server times in analysis_jobs are local wall-clock strings ("2026-12-06 19:25:16"; server = this PC). */
export function parseLocal(ts: string | null | undefined): number | null {
  if (!ts) return null;
  const m = ts.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})/);
  if (!m) return null;
  return new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime();
}
