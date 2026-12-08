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
    expect(answerLabel(makeIncident({ decision_tier: "uncertain", primary_prediction: "Non-Violent" }))).toBe(
      "Uncertain · most likely Stealing (66%)",
    );
    expect(answerLabel(makeIncident({ detected_category: "NormalVideos", primary_prediction: "Non-Violent" }))).toBe("Normal");
    expect(answerLabel(makeIncident({ mode: "fast", decision_tier: "top3_only" }))).toBe("Suspicious activity");
    expect(answerLabel(makeIncident({ mode: "fast", primary_prediction: "Non-Violent" }))).toBe("Not flagged · p = 0.34");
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

describe("8.3 wording", () => {
  it("uncertain reads 'Uncertain · most likely <top-1> (<p>%)', never 'Uncertain 38%'", async () => {
    const { uncertainLabel, answerConfidence } = await import("./incident");
    // videoplayback_7.mp4, accurate, 2026-12-06
    const inc = makeIncident({
      decision_tier: "uncertain",
      detected_category: "Shooting",
      confidence_score: 0.38,
      top3: [
        { class: "Shooting", p: 0.37828 },
        { class: "Explosion", p: 0.31684 },
        { class: "Assault", p: 0.07254 },
      ],
    });
    expect(answerLabel(inc)).toBe("Uncertain · most likely Shooting (38%)");
    expect(uncertainLabel(inc)).toBe("Uncertain · most likely Shooting (38%)");
    expect(answerConfidence(inc)).toBeNull();
    expect(answerConfidence(makeIncident())).toBe(0.66);
  });

  it("flag probability: recorded details first, fast rows from their stored confidence", async () => {
    const { flagProbability } = await import("./incident");
    expect(flagProbability(makeIncident({ details: { binary: { p_anomalous: 0.994, violent: true, threshold: 0.753 } } }))).toEqual({
      p: 0.994,
      threshold: 0.753,
    });
    expect(flagProbability(makeIncident({ mode: "fast", confidence_score: 0.99 }))).toEqual({ p: 0.99, threshold: null });
    expect(flagProbability(makeIncident({ mode: "fast", primary_prediction: "Non-Violent", confidence_score: 0.8 }))!.p).toBeCloseTo(0.2);
    expect(flagProbability(makeIncident())).toBeNull(); // accurate before 8.3: not recorded
    expect(flagProbability(legacyIncident())).toBeNull();
  });
});
