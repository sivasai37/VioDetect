import { describe, expect, it } from "vitest";
import { answerLabel, answerType, parseLocal, peakOf, srcId, v3Only } from "./incident";
import { legacyIncident, makeIncident } from "@/test/fixtures";

describe("incident wording", () => {
  it("ids", () => {
    expect(srcId(59)).toBe("SRC-0059");
    expect(srcId(12345)).toBe("SRC-12345");
  });

  it("answer by mode and tier", () => {
    expect(answerLabel(makeIncident())).toBe("Stealing");
    expect(answerLabel(makeIncident({ decision_tier: "group", group_label: "Theft" }))).toBe("Group: Theft");
    expect(answerLabel(makeIncident({ decision_tier: "uncertain", primary_prediction: "Non-Violent" }))).toBe("Uncertain");
    expect(answerLabel(makeIncident({ detected_category: "NormalVideos", primary_prediction: "Non-Violent" }))).toBe("Normal");
    expect(answerLabel(makeIncident({ mode: "fast", decision_tier: "top3_only" }))).toBe("Suspicious activity");
    expect(answerLabel(makeIncident({ mode: "fast", primary_prediction: "Non-Violent" }))).toBe("Not flagged");
    expect(answerLabel(legacyIncident())).toBe("Normal");
    expect(answerType(makeIncident({ mode: "fast" }))).toBe("top-3 only");
    expect(answerType(makeIncident({ decision_tier: "group" }))).toBe("group");
    expect(answerType(legacyIncident())).toBe("—");
  });

  it("peak is the highest segment", () => {
    expect(peakOf(makeIncident().timeline)?.t_start).toBe(42);
    expect(peakOf(null)).toBeNull();
  });

  it("wall hides legacy rows", () => {
    const rows = [makeIncident({ id: 60 }), legacyIncident(54), makeIncident({ id: 58 })];
    expect(v3Only(rows).map((r) => r.id)).toEqual([60, 58]);
    expect(v3Only(undefined)).toEqual([]);
  });

  it("job times are local wall-clock strings", () => {
    expect(parseLocal("2026-12-06 19:25:16")).toBe(new Date(2026, 11, 6, 19, 25, 16).getTime());
    expect(parseLocal(null)).toBeNull();
    expect(parseLocal("bad")).toBeNull();
  });
});
