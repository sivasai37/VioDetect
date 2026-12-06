import { useEffect, useRef } from "react";
import { useNavigate } from "react-router-dom";
import { useIncidents, useSystemStatus } from "@/hooks/useConsole";
import { answerLabel, srcId } from "@/lib/incident";

/**
 * Browser notification for each **new** CRITICAL v3 incident while a console page is open, when the
 * "Browser" channel is on (Alert Configuration) and the browser allowed notifications.
 * Incidents already present when the page opened are not announced.
 */
export function useBrowserAlerts() {
  const { data: rows } = useIncidents();
  const { data: status } = useSystemStatus();
  const seen = useRef<Set<number> | null>(null);
  const navigate = useNavigate();
  const enabled = !!status?.alerts.channels.browser.enabled;

  useEffect(() => {
    if (!rows) return;
    if (seen.current === null) {
      seen.current = new Set(rows.map((r) => r.id));
      return;
    }
    const fresh = rows.filter((r) => !seen.current!.has(r.id));
    fresh.forEach((r) => seen.current!.add(r.id));
    if (!enabled || typeof Notification === "undefined" || Notification.permission !== "granted") return;
    for (const r of fresh) {
      if (r.legacy || r.severity !== "CRITICAL") continue;
      const n = new Notification(`VioDetect: ${answerLabel(r)}`, { body: `${srcId(r.id)} · ${r.filename}`, tag: `incident-${r.id}` });
      n.onclick = () => {
        window.focus();
        navigate(`/incidents/${r.id}`);
      };
    }
  }, [rows, enabled, navigate]);
}
