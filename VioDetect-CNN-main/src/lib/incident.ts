// How an incident row is worded on every console page (Wall tiles, feed, Log, Detail). Pure, unit-tested.
import type { Incident, TimelineSegment } from "@/types/console";

const NORMAL = "NormalVideos";

/** Display id. Ids are the database ids, zero-padded: SRC-0059. */
export const srcId = (id: number) => `SRC-${String(id).padStart(4, "0")}`;

/** The answer in words, by mode and decision tier. */
export function answerLabel(inc: Incident): string {
  if (inc.legacy) return inc.detected_category === NORMAL ? "Normal" : inc.detected_category;
  if (inc.mode === "fast") return inc.primary_prediction === "Violent" ? "Suspicious activity" : "Not flagged";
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

/** Wall and feed show v3 analyses only; legacy CNN rows are listed in the Incident Log. */
export const v3Only = (rows: Incident[] | undefined) => (rows ?? []).filter((r) => !r.legacy);

/** Server times in analysis_jobs are local wall-clock strings ("2026-12-06 19:25:16"; server = this PC). */
export function parseLocal(ts: string | null | undefined): number | null {
  if (!ts) return null;
  const m = ts.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})/);
  if (!m) return null;
  return new Date(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]).getTime();
}
