import { describe, expect, it } from "vitest";
import {
  channelBadges,
  fmtThreshold,
  formatClock,
  formatLocal,
  modeTestSummary,
  pct,
  queueText,
  thresholdFor,
} from "./console";
import { makeStatus } from "@/test/fixtures";

describe("time formatting", () => {
  it("shows UTC database times in local time", () => {
    // live DB row #54: 2026-11-02 17:51:24 UTC = 23:21 IST (as in the approved mockup)
    expect(formatLocal("2026-11-02T17:51:24Z", { timeZone: "Asia/Kolkata" })).toBe("2026-11-02 23:21");
    expect(formatLocal("2026-11-02T17:51:24Z", { timeZone: "UTC", seconds: true })).toBe("2026-11-02 17:51:24");
    expect(formatLocal(null)).toBe("");
    expect(formatLocal("not a date")).toBe("");
  });

  it("formats video positions", () => {
    expect(formatClock(43.2)).toBe("00:43");
    expect(formatClock(61)).toBe("01:01");
    expect(formatClock(3723)).toBe("1:02:03");
    expect(formatClock(null)).toBe("--:--");
  });

  it("formats percentages", () => {
    expect(pct(0.657)).toBe("66%");
    expect(pct(undefined)).toBe("—");
  });
});

describe("per-mode facts", () => {
  it("test-set results are computed from counts (docs/v3_phase7_backend.md 7.3)", () => {
    const f = modeTestSummary("fast");
    const a = modeTestSummary("accurate");
    expect(f.recall).toBeCloseTo(0.921, 3);
    expect(f.falseAlarmRate).toBeCloseTo(0.1, 3);
    expect(a.recall).toBeCloseTo(0.936, 3);
    expect(a.falseAlarmRate).toBeCloseTo(0.0667, 3);
    // the texts on the Analyze page
    expect([pct(f.recall), pct(f.falseAlarmRate), pct(a.recall), pct(a.falseAlarmRate)]).toEqual([
      "92%",
      "10%",
      "94%",
      "7%",
    ]);
  });

  it("threshold comes from the status (bundle manifest), per mode", () => {
    const s = makeStatus();
    expect(fmtThreshold(thresholdFor(s, "fast"))).toBe("0.71");
    expect(fmtThreshold(thresholdFor(s, "accurate"))).toBe("0.75");
    expect(fmtThreshold(thresholdFor(undefined, "fast"))).toBe("—");
  });
});

describe("status bar text", () => {
  it("channels: yes/no facts, no destinations", () => {
    expect(channelBadges(makeStatus())).toEqual([
      { label: "TELEGRAM ON", tone: "ok" },
      { label: "EMAIL ON · NO SMTP CREDENTIALS", tone: "warn" },
      { label: "BROWSER ON", tone: "ok" },
    ]);
    const s = makeStatus();
    s.alerts.channels.telegram = { ...s.alerts.channels.telegram, destination_set: false };
    s.alerts.channels.email = { ...s.alerts.channels.email, enabled: false };
    s.alerts.channels.browser.enabled = false;
    expect(channelBadges(s).map((b) => b.label)).toEqual(["TELEGRAM ON · NO DESTINATION", "EMAIL OFF", "BROWSER OFF"]);
    const paused = makeStatus();
    paused.alerts.server_alerts_enabled = false;
    expect(channelBadges(paused)[0].label).toMatch(/PAUSED/);
  });

  it("queue", () => {
    expect(queueText(makeStatus())).toBe("idle");
    const s = makeStatus({
      queue: {
        queued: 2,
        running: { id: "j", filename: "a.mp4", mode: "accurate", stage: "features", progress: 0.4, started_at: null },
      },
    });
    expect(queueText(s)).toBe("running ACCURATE 40% · 2 waiting");
  });
});
