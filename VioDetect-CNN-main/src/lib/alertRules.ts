// "When an alert is sent", in plain words: the text of the Alert Configuration page (built in 8.4).
// Must match backend/services/v3_engine.py alert_for() and notification_service.py.
// Decision 2026-12-06 (8.4): every CRITICAL video sends an alert; the 60 s cooldown stays.
import { fmtThreshold, thresholdFor } from "@/lib/console";
import type { SystemStatus } from "@/types/console";

export interface AlertRule {
  title: string;
  text: string;
}

export function alertRules(s: SystemStatus | undefined): AlertRule[] {
  const fast = fmtThreshold(thresholdFor(s, "fast"));
  const acc = fmtThreshold(thresholdFor(s, "accurate"));
  const slider = s?.alerts.settings_threshold;
  const sliderText = slider == null ? "the slider" : `the slider (now ${Math.round(slider * 100)}%)`;
  const cooldown = s ? `${Math.round(s.alerts.cooldown_s)} s` : "the cooldown";
  return [
    {
      title: "Fast mode",
      text: `alerts as "Suspicious activity" when the video is flagged violent (p ≥ ${fast}, its own tested threshold). The slider does not apply; fast mode never names a class.`,
    },
    {
      title: "Accurate mode, class or group",
      text: `alerts with that class or group (Theft, Violence, Fire) when its calibrated confidence is at or above ${sliderText}.`,
    },
    {
      title: "Accurate mode, any other CRITICAL result",
      text: `below the slider, "Normal" while the violence flag fires (p ≥ ${acc}), or "uncertain" while flagged: alerts as "Suspicious activity (most likely <top class>, <p>%)". Every CRITICAL video sends an alert; results that are not CRITICAL never do and stay in the Incident Log.`,
    },
    {
      title: "Cooldown",
      text: `at most one alert per source every ${cooldown}; later ones are logged, not sent.`,
    },
    {
      title: "Content",
      text: "each alert carries the label, the confidence (or the flag's p and threshold), the mode, the peak time in the video, the file name, the time, and the peak snapshot (email attachment, Telegram photo).",
    },
  ];
}
