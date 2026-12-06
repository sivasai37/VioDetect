import { Link, useParams } from "react-router-dom";
import { PageTitle } from "@/components/console/ConsoleLayout";
import { useIncident } from "@/hooks/useConsole";
import { apiUrl } from "@/api/consoleApi";
import { MODE_LABEL, formatLocal, pct } from "@/lib/console";
import { answerLabel, srcId } from "@/lib/incident";
import { SeverityTag } from "./MonitoringWall";

/**
 * Phase 8.1: the console's routes exist; each page is built in its own step. Until then the old page stays
 * reachable under /classic/... so nothing that worked before is lost.
 */
function Upcoming({ title, step, classic }: { title: string; step: string; classic?: { to: string; label: string } }) {
  return (
    <>
      <PageTitle>{title}</PageTitle>
      <section className="bg-cc-panel border border-cc-line rounded-lg p-4 leading-relaxed" aria-label="Status of this page">
        <p className="m-0 font-mono text-xs tracking-[0.06em] text-cc-amber">BUILT IN STEP {step}</p>
        <p className="mt-2 mb-0 text-cc-soft">
          This page is part of the new console and arrives in step {step}.
          {classic && (
            <>
              {" "}
              Until then, use the{" "}
              <Link to={classic.to} className="text-cc-accent hover:text-[#B5E1FA]">
                {classic.label}
              </Link>
              .
            </>
          )}
        </p>
      </section>
    </>
  );
}

/** Interim (8.2): a short real summary, so a finished analysis lands somewhere useful. Full page in 8.3. */
export function IncidentDetail() {
  const { id } = useParams();
  const num = Number(id);
  const { data: inc, isLoading, isError } = useIncident(Number.isFinite(num) ? num : undefined);
  return (
    <>
      <PageTitle>{`Incident ${Number.isFinite(num) ? srcId(num) : id ?? ""}`}</PageTitle>
      {isLoading && <p className="m-0 text-cc-dim">Loading…</p>}
      {isError && <p className="m-0 text-cc-red">Incident not found.</p>}
      {inc && (
        <section className="bg-cc-panel border border-cc-line rounded-lg p-4 flex flex-wrap gap-4" aria-label="Summary">
          {inc.snapshot_url && (
            <img
              src={apiUrl(inc.snapshot_url)}
              alt={`Peak frame of ${srcId(inc.id)}`}
              className="w-[240px] max-w-full rounded border border-cc-line2"
            />
          )}
          <div className="flex flex-col gap-1.5 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <SeverityTag severity={inc.severity} />
              <span className="text-xl font-bold text-cc-hi">{answerLabel(inc)}</span>
              <span className="font-mono text-cc-dim">{pct(inc.confidence_score)}</span>
            </div>
            <div className="font-mono text-xs text-cc-dim">
              {inc.filename} · {inc.mode ? MODE_LABEL[inc.mode] : "LEGACY"} · {formatLocal(inc.timestamp_utc)}
            </div>
            {inc.top3 && (
              <div className="text-xs text-cc-soft">
                Top-3: {inc.top3.map((c) => `${c.class} ${pct(c.p)}`).join(" · ")}
              </div>
            )}
            {inc.ground_truth && (
              <div className="text-xs text-cc-amber">Ground truth (test set): {inc.ground_truth.class}</div>
            )}
            <p className="m-0 mt-2 font-mono text-[11px] text-cc-amber">
              FULL INCIDENT PAGE (PLAYER, TIMELINE, REPORT, EXPORT, DELETE) ARRIVES IN STEP 8.3
            </p>
          </div>
        </section>
      )}
    </>
  );
}
export const IncidentLog = () => (
  <Upcoming title="Incident Log" step="8.4" classic={{ to: "/classic/history", label: "classic history" }} />
);
export const OperationsDashboard = () => (
  <Upcoming title="Operations Dashboard" step="8.4" classic={{ to: "/classic/analytics", label: "classic analytics" }} />
);
export const AlertConfiguration = () => (
  <Upcoming title="Alert Configuration" step="8.4" classic={{ to: "/classic/settings", label: "classic settings" }} />
);

/** Placeholder until the live section (planned after 8.5). Same content as the approved mockup. */
export function LiveCamera() {
  return (
    <div className="flex flex-col gap-3.5 max-w-[1080px]">
      <PageTitle>Live Camera</PageTitle>
      <div className="relative aspect-video max-h-[480px] bg-cc-well border border-cc-line2 rounded-lg flex flex-col items-center justify-center gap-2.5 text-center p-5">
        <div className="font-mono absolute top-3 left-3.5 text-xs text-[#5C6E7E]">CAM —</div>
        <div className="font-mono absolute top-3 right-3.5 text-xs text-[#5C6E7E]">○ NOT RECORDING</div>
        <div className="font-mono text-sm tracking-[0.2em] text-cc-amber">LIVE MODE IS BEING UPGRADED</div>
        <p className="max-w-[520px] text-cc-soft leading-relaxed m-0">
          The v3 models analyse video clips, not single frames. Live analysis returns with a rolling buffer. Until then,
          record a clip and use{" "}
          <Link to="/analyze" className="text-cc-accent hover:text-[#B5E1FA]">
            Analyze Footage
          </Link>
          .
        </p>
        <button
          disabled
          className="min-h-[44px] px-[18px] rounded-md border border-cc-line2 bg-cc-panel text-cc-faint cursor-not-allowed"
        >
          Start camera (unavailable)
        </button>
      </div>
      <section aria-labelledby="live-planned" className="bg-cc-panel border border-cc-line rounded-lg px-4 py-3.5">
        <h2 id="live-planned" className="font-mono m-0 mb-2.5 text-xs text-cc-dim tracking-[0.06em]">
          PLANNED · AFTER 8.5
        </h2>
        <ul className="m-0 pl-[18px] flex flex-col gap-2 leading-normal list-disc">
          <li>
            <strong className="text-cc-hi">Webcam, rolling buffer:</strong> keep the last ~16 s, run fast mode about every 5
            s, flag the tile and alert on detection.
          </li>
          <li>
            <strong className="text-cc-hi">Simulated CCTV feed:</strong> play a chosen video as a camera tile labelled
            SIMULATED FEED with a REC overlay, analyse it as it plays, flash the tile red and send the Telegram alert on
            detection.
          </li>
          <li>Latency will be measured on this machine's GPU before it is shown here.</li>
        </ul>
      </section>
    </div>
  );
}

export function ConsoleNotFound() {
  return (
    <>
      <PageTitle>Page not found</PageTitle>
      <p className="text-cc-soft m-0">
        No console page at this address. <Link to="/" className="text-cc-accent">Back to the Monitoring Wall</Link>.
      </p>
    </>
  );
}
