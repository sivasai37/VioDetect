import { Link } from "react-router-dom";
import { PageTitle } from "@/components/console/ConsoleLayout";
import { useIncidents, useRecentJobs, useSystemStatus } from "@/hooks/useConsole";
import { apiUrl } from "@/api/consoleApi";
import { MODE_LABEL, SEVERITY_COLOR, SEVERITY_MEANING, formatClock, formatLocal, pct } from "@/lib/console";
import { answerConfidence, answerLabel, peakOf, srcId, v3Only } from "@/lib/incident";
import type { Incident, JobSummary, Severity } from "@/types/console";

const TILE_COUNT = 6;
const FEED_COUNT = 15;

export function SeverityTag({ severity, solid = true }: { severity: Severity; solid?: boolean }) {
  const c = SEVERITY_COLOR[severity];
  return (
    <span
      className="font-mono text-[11px] font-bold px-1.5 py-0.5 rounded-[3px]"
      style={solid ? { background: c, color: "#0A0F14" } : { color: c }}
    >
      {solid ? severity : `■ ${severity}`}
    </span>
  );
}

const overlay = "font-mono absolute text-[11px] px-1.5 py-0.5 rounded-[3px] bg-[rgba(4,7,10,0.75)]";

function Tile({ inc }: { inc: Incident }) {
  const peak = peakOf(inc.timeline);
  const color = SEVERITY_COLOR[inc.severity];
  const label = answerLabel(inc);
  return (
    <Link
      to={`/incidents/${inc.id}`}
      className="block no-underline text-inherit bg-cc-panel border border-cc-line rounded-md overflow-hidden hover:border-cc-activeline focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
      aria-label={`${srcId(inc.id)}, ${inc.severity}, ${label}, ${inc.filename}`}
      data-testid="wall-tile"
    >
      <div className="relative aspect-[16/10] bg-cc-well" style={{ borderBottom: `2px solid ${color}` }}>
        {inc.snapshot_url ? (
          <img
            src={apiUrl(inc.snapshot_url)}
            alt={`Peak frame of ${srcId(inc.id)}`}
            className="absolute inset-0 w-full h-full object-cover"
            loading="lazy"
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center text-[11px] text-cc-faint">no snapshot</div>
        )}
        <div className={`${overlay} top-1.5 left-1.5 text-cc-hi`}>{srcId(inc.id)}</div>
        {peak && <div className={`${overlay} top-1.5 right-1.5 text-cc-hi`}>PEAK {formatClock(peak.t_start)}</div>}
        <div className={`${overlay} bottom-1.5 left-1.5 text-cc-soft`}>{formatLocal(inc.timestamp_utc)}</div>
        <div className="absolute bottom-1.5 right-1.5">
          <SeverityTag severity={inc.severity} />
        </div>
      </div>
      <div className="px-[11px] py-[9px]">
        <div className="font-semibold text-cc-hi">
          {label}{" "}
          {answerConfidence(inc) != null && <span className="font-mono text-xs text-cc-dim">{pct(answerConfidence(inc))}</span>}
        </div>
        <div className="font-mono text-[11px] text-cc-dim whitespace-nowrap overflow-hidden text-ellipsis">
          {inc.filename} · {inc.mode ? MODE_LABEL[inc.mode] : ""}
        </div>
      </div>
    </Link>
  );
}

function Feed({ rows }: { rows: Incident[] }) {
  return (
    <section aria-labelledby="feed-h" className="bg-cc-panel border border-cc-line rounded-lg">
      <h2 id="feed-h" className="font-mono m-0 px-3.5 pt-3 pb-2 text-xs text-cc-dim tracking-[0.06em]">
        INCIDENT FEED · NEWEST FIRST
      </h2>
      <ol className="m-0 p-0 list-none">
        {rows.map((r) => (
          <li key={r.id} className="border-t border-cc-row">
            <Link
              to={`/incidents/${r.id}`}
              className="grid grid-cols-[92px_84px_1fr] gap-2 items-baseline px-3.5 py-2 no-underline text-inherit hover:bg-cc-active focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
            >
              <span className="font-mono text-[11px] text-cc-soft">{formatLocal(r.timestamp_utc).slice(5)}</span>
              <SeverityTag severity={r.severity} solid={false} />
              <span className="min-w-0 truncate">
                <span className="text-cc-hi">{answerLabel(r)}</span>{" "}
                <span className="font-mono text-[11px] text-cc-dim">
                  {srcId(r.id)} · {r.filename}
                </span>
              </span>
            </Link>
          </li>
        ))}
      </ol>
    </section>
  );
}

const JOB_STATUS_COLOR: Record<string, string> = {
  done: "text-cc-green",
  failed: "text-cc-red",
  running: "text-cc-accent",
  queued: "text-cc-amber",
};

function QueueBox() {
  const { data: s } = useSystemStatus();
  const { data: jobs } = useRecentJobs();
  const running = s?.queue.running;
  return (
    <section aria-labelledby="queue-h" className="bg-cc-panel border border-cc-line rounded-lg px-3.5 py-3" data-testid="queue-box">
      <h2 id="queue-h" className="font-mono m-0 mb-2 text-xs text-cc-dim tracking-[0.06em]">
        ANALYSIS QUEUE
      </h2>
      {running ? (
        <div className="mb-2">
          <div className="flex justify-between gap-2 text-cc-hi">
            <span className="truncate">{running.filename}</span>
            <span className="font-mono text-[11px] text-cc-accent">
              {MODE_LABEL[running.mode]} {pct(running.progress)}
            </span>
          </div>
          <div
            className="h-1.5 bg-[#16222D] rounded mt-1.5"
            role="progressbar"
            aria-label={`Analysing ${running.filename}`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(running.progress * 100)}
          >
            <div className="h-1.5 bg-cc-accent rounded" style={{ width: `${Math.round(running.progress * 100)}%` }} />
          </div>
        </div>
      ) : (
        <p className="m-0 mb-2 font-mono text-cc-hi">{s ? "Idle" : "—"}</p>
      )}
      {!!s?.queue.queued && <p className="m-0 mb-2 font-mono text-xs text-cc-amber">{s.queue.queued} waiting</p>}
      {!!jobs?.length && (
        <ul className="m-0 p-0 list-none flex flex-col gap-1 text-xs">
          {jobs.slice(0, 5).map((j: JobSummary) => (
            <li key={j.id} className="flex justify-between gap-2">
              <span className="truncate text-cc-soft">
                {j.detection_id != null && j.status === "done" ? (
                  <Link to={`/incidents/${j.detection_id}`} className="text-cc-soft hover:text-cc-accent">
                    {j.filename}
                  </Link>
                ) : (
                  j.filename
                )}
              </span>
              <span className={`font-mono text-[11px] ${JOB_STATUS_COLOR[j.status] ?? "text-cc-dim"}`}>
                {MODE_LABEL[j.mode]} · {j.status.toUpperCase()}
              </span>
            </li>
          ))}
        </ul>
      )}
      <Link
        to="/analyze"
        className="mt-3 inline-flex items-center min-h-[40px] px-3.5 rounded-md bg-cc-button text-white font-semibold no-underline hover:brightness-110"
      >
        Analyze footage
      </Link>
    </section>
  );
}

function Legend() {
  return (
    <p className="m-0 text-[11px] text-cc-faint">
      {(Object.keys(SEVERITY_MEANING) as Severity[]).map((k, i) => (
        <span key={k}>
          {i > 0 && " · "}
          <span style={{ color: SEVERITY_COLOR[k] }}>{k}</span> = {SEVERITY_MEANING[k]}
        </span>
      ))}
      . Legacy CNN rows are not shown here; they are listed in the{" "}
      <Link to="/log" className="text-cc-accent">
        Incident Log
      </Link>
      .
    </p>
  );
}

export function MonitoringWall() {
  const { data, isLoading, isError } = useIncidents();
  const rows = v3Only(data);
  const tiles = rows.slice(0, TILE_COUNT);

  return (
    <>
      <PageTitle aside={data ? `RECENT INCIDENTS · v3 ANALYSES ONLY · ${rows.length}` : undefined}>Monitoring Wall</PageTitle>
      <div className="flex flex-wrap gap-3.5 items-start">
        <div className="flex-[3_1_560px] min-w-0 flex flex-col gap-3">
          {isLoading && <p role="status" className="m-0 text-cc-dim">Loading incidents…</p>}
          {isError && <p role="alert" className="m-0 text-cc-red">Could not load incidents from the backend.</p>}
          {data && rows.length === 0 && (
            <section className="bg-cc-panel border border-cc-line rounded-lg p-4 text-cc-soft">
              No v3 analyses yet.{" "}
              <Link to="/analyze" className="text-cc-accent">
                Analyze footage
              </Link>{" "}
              to see incidents here.
            </section>
          )}
          {tiles.length > 0 && (
            <div className="grid gap-3 grid-cols-[repeat(auto-fill,minmax(230px,1fr))]" aria-label="Recent incidents">
              {tiles.map((t) => (
                <Tile key={t.id} inc={t} />
              ))}
            </div>
          )}
          <Legend />
        </div>
        <div className="flex-[1_1_300px] min-w-0 flex flex-col gap-3">
          <QueueBox />
          {rows.length > 0 && <Feed rows={rows.slice(0, FEED_COUNT)} />}
        </div>
      </div>
    </>
  );
}
