import { describe, expect, it } from "vitest";
import { alertRules } from "./alertRules";
import { makeStatus } from "@/test/fixtures";

describe("alert rules text", () => {
  it("uses live thresholds per mode, the slider and the cooldown", () => {
    const r = alertRules(makeStatus());
    const byTitle = Object.fromEntries(r.map((x) => [x.title, x.text]));
    expect(byTitle["Fast mode"]).toContain("p ≥ 0.71");
    expect(byTitle["Accurate mode, class or group"]).toContain("the slider (now 60%)");
    expect(byTitle["Accurate mode, any other CRITICAL result"]).toContain("p ≥ 0.75");
    expect(byTitle["Accurate mode, any other CRITICAL result"]).toContain("Suspicious activity (most likely <top class>, <p>%)");
    expect(byTitle["Accurate mode, any other CRITICAL result"]).toContain("Every CRITICAL video sends an alert");
    expect(byTitle["Cooldown"]).toContain("every 60 s");
    expect(r.map((x) => x.text).join(" ")).not.toMatch(/never alerts/);
  });
});
