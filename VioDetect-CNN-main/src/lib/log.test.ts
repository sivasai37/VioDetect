import { describe, expect, it } from "vitest";
import { NO_FILTERS, dashboardCounts, filterIncidents } from "./log";
import { legacyIncident, makeIncident } from "@/test/fixtures";

const IST = "Asia/Kolkata";
const rows = [
  makeIncident({ id: 63, mode: "fast", decision_tier: "top3_only", timestamp_utc: "2026-12-06T15:52:54Z" }),
  makeIncident({ id: 62, decision_tier: "group", group_label: "Theft", timestamp_utc: "2026-12-06T15:11:34Z" }),
  makeIncident({
    id: 60,
    filename: "videoplayback_7.mp4",
    decision_tier: "uncertain",
    detected_category: "Shooting",
    top3: [{ class: "Shooting", p: 0.38 }],
    timestamp_utc: "2026-12-06T17:48:16Z",
  }),
  makeIncident({
    id: 61,
    mode: "fast",
    primary_prediction: "Non-Violent",
    severity: "REVIEW",
    top3: [{ class: "Robbery", p: 0.3 }],
    timestamp_utc: "2026-12-06T18:40:00Z", // 00:10 IST on 2026-12-07
  }),
  makeIncident({
    id: 64,
    mode: "fast",
    top3: [{ class: "NormalVideos", p: 0.4 }],
    timestamp_utc: "2026-12-06T16:00:00Z",
  }),
  { ...legacyIncident(54), timestamp_utc: "2026-11-02T17:51:24Z" },
  { ...legacyIncident(12), primary_prediction: "Violent", severity: "CRITICAL" as const, detected_category: "Fighting", timestamp_utc: "2026-09-13T10:00:00Z" },
];

const ids = (r: { id: number }[]) => r.map((x) => x.id);

describe("Incident Log filters", () => {
  it("no filters keeps everything", () => {
    expect(filterIncidents(rows, NO_FILTERS, IST)).toHaveLength(rows.length);
  });
  it("severity, mode (incl. legacy) and answer type", () => {
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, severity: "REVIEW" }, IST))).toEqual([61]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, mode: "legacy" }, IST))).toEqual([54, 12]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, mode: "accurate" }, IST))).toEqual([62, 60]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, type: "uncertain" }, IST))).toEqual([60]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, type: "top3_only" }, IST))).toEqual([63, 61, 64]);
  });
  it("dates are local days, inclusive", () => {
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, from: "2026-12-07" }, IST))).toEqual([61]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, from: "2026-11-02", to: "2026-11-02" }, IST))).toEqual([54]);
  });
  it("search matches file name, answer and classes", () => {
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, q: "videoplayback" }, IST))).toEqual([60]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, q: "theft" }, IST))).toEqual([62]);
    expect(ids(filterIncidents(rows, { ...NO_FILTERS, q: "fighting" }, IST))).toEqual([12]);
  });
});

describe("dashboard counts", () => {
  const c = dashboardCounts(rows, IST);
  it("totals and severity split", () => {
    expect([c.total, c.v3, c.legacy]).toEqual([7, 5, 2]);
    expect(c.severity.CRITICAL).toEqual({ all: 5, v3: 4, legacy: 1 });
    expect(c.severity.REVIEW.all).toBe(1);
    expect(c.severity.CLEAR).toEqual({ all: 1, v3: 0, legacy: 1 });
  });
  it("per local day, chronological, with v3 share", () => {
    expect(c.perDay.map((d) => [d.key, d.n])).toEqual([
      ["2026-09-13", 1],
      ["2026-11-02", 1],
      ["2026-12-06", 4], // #60 at 17:48 UTC is 23:18 IST, still 12-06
      ["2026-12-07", 1], // #61 at 18:40 UTC is 00:10 IST
    ]);
    expect(c.perDayV3["2026-12-07"]).toBe(1);
  });
  it("mode, type and top-1 class of v3 analyses", () => {
    expect(c.byMode.map((m) => m.n)).toEqual([3, 2]);
    expect(Object.fromEntries(c.byType.map((t) => [t.key, t.n]))).toEqual({ top3_only: 3, class: 0, group: 1, uncertain: 1 });
    expect(c.topClass[0]).toEqual({ key: "Stealing", label: "Stealing", n: 2 });
    expect(c.fastNormalFirstButFlagged).toBe(1);
  });
});
