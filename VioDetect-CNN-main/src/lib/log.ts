// Incident Log filters and Operations Dashboard counts. Pure functions over GET /history rows; every number on
// those pages comes from here (never typed by hand).
import { formatLocal } from "@/lib/console";
import { answerLabel, answerType } from "@/lib/incident";
import type { Incident, Mode, Severity } from "@/types/console";

export interface LogFilters {
  severity: "all" | Severity;
  mode: "all" | Mode | "legacy";
  type: "all" | "class" | "group" | "uncertain" | "top3_only";
  from: string; // "YYYY-MM-DD" local, inclusive; "" = open
  to: string;
  q: string;
}

export const NO_FILTERS: LogFilters = { severity: "all", mode: "all", type: "all", from: "", to: "", q: "" };

/** Local calendar day of a row ("2026-11-02"); ``timeZone`` only for tests. */
export const localDay = (inc: Incident, timeZone?: string) => formatLocal(inc.timestamp_utc, { timeZone }).slice(0, 10);

export function filterIncidents(rows: Incident[], f: LogFilters, timeZone?: string): Incident[] {
  const q = f.q.trim().toLowerCase();
  return rows.filter((r) => {
    if (f.severity !== "all" && r.severity !== f.severity) return false;
    if (f.mode === "legacy" && !r.legacy) return false;
    if (f.mode !== "all" && f.mode !== "legacy" && r.mode !== f.mode) return false;
    if (f.type !== "all") {
      if (r.legacy) return false;
      const t = r.mode === "fast" ? "top3_only" : r.decision_tier;
      if (t !== f.type) return false;
    }
    if (f.from || f.to) {
      const d = localDay(r, timeZone);
      if (f.from && d < f.from) return false;
      if (f.to && d > f.to) return false;
    }
    if (q) {
      const hay = [r.filename, answerLabel(r), r.detected_category, r.group_label ?? "", ...(r.top3 ?? []).map((c) => c.class)]
        .join(" ")
        .toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
}

export const typeLabel = answerType;

// ------------------------------------------------------------------------------------------ dashboard
export interface Count {
  key: string;
  label: string;
  n: number;
}

const countBy = (rows: Incident[], key: (r: Incident) => string | null): Map<string, number> => {
  const m = new Map<string, number>();
  for (const r of rows) {
    const k = key(r);
    if (k != null) m.set(k, (m.get(k) ?? 0) + 1);
  }
  return m;
};

export interface DashboardCounts {
  total: number;
  v3: number;
  legacy: number;
  severity: Record<Severity, { all: number; v3: number; legacy: number }>;
  perDay: Count[]; // chronological, local days with at least one record
  perDayV3: Record<string, number>;
  byMode: Count[];
  byType: Count[];
  topClass: Count[]; // v3 top-1 class, most frequent first
  fastNormalFirstButFlagged: number;
}

export function dashboardCounts(rows: Incident[], timeZone?: string): DashboardCounts {
  const v3 = rows.filter((r) => !r.legacy);
  const sev = (list: Incident[], s: Severity) => list.filter((r) => r.severity === s).length;
  const severity = Object.fromEntries(
    (["CRITICAL", "REVIEW", "CLEAR"] as Severity[]).map((s) => [
      s,
      { all: sev(rows, s), v3: sev(v3, s), legacy: sev(rows.filter((r) => r.legacy), s) },
    ]),
  ) as DashboardCounts["severity"];

  const days = countBy(rows, (r) => localDay(r, timeZone) || null);
  const daysV3 = countBy(v3, (r) => localDay(r, timeZone) || null);
  const modes = countBy(v3, (r) => r.mode);
  const types = countBy(v3, (r) => (r.mode === "fast" ? "top3_only" : r.decision_tier));
  const classes = countBy(v3, (r) => r.top3?.[0]?.class ?? r.detected_category);

  const TYPE_LABEL: Record<string, string> = { top3_only: "Top-3 only (fast)", class: "Class", group: "Group", uncertain: "Uncertain" };
  return {
    total: rows.length,
    v3: v3.length,
    legacy: rows.length - v3.length,
    severity,
    perDay: [...days.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([k, n]) => ({ key: k, label: k, n })),
    perDayV3: Object.fromEntries(daysV3),
    byMode: (["fast", "accurate"] as Mode[]).map((m) => ({ key: m, label: m === "fast" ? "Fast" : "Accurate", n: modes.get(m) ?? 0 })),
    byType: ["top3_only", "class", "group", "uncertain"].map((t) => ({ key: t, label: TYPE_LABEL[t], n: types.get(t) ?? 0 })),
    topClass: [...classes.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([k, n]) => ({ key: k, label: k, n })),
    fastNormalFirstButFlagged: v3.filter(
      (r) => r.mode === "fast" && r.severity === "CRITICAL" && r.top3?.[0]?.class === "NormalVideos",
    ).length,
  };
}
