import { Link } from "react-router-dom";
import { PANEL, PageTitle, SECTION_TITLE } from "@/components/console/ConsoleLayout";
import { useIncidents, useRecentJobs, useSystemStatus } from "@/hooks/useConsole";
import { apiUrl } from "@/api/consoleApi";
import { MODE_LABEL, MODE_NAME, SEVERITY_COLOR, SEVERITY_MEANING, formatLocal, pct } from "@/lib/console";
import { answerConfidence, answerLabel, peakOf, srcId, timelineClock, v3Only } from "@/lib/incident";
import type { Incident, JobSummary, Severity } from "@/types/console";

const TILE_COUNT = 6;
const FEED_COUNT = 10;

export function SeverityTag({ severity, solid = true }: { severity: Severity; solid?: boolean }) {
  const c = SEVERITY_COLOR[severity];
  return (
    <span
      className="font-mono text-xs font-bold px-2 py-[3px] rounded whitespace-nowrap"
      style={solid ? { background: c, color: "var(--cc-badgeink)" } : { color: c }}
    >
      {solid ? severity : `■ ${severity}`}
    </span>
  );
}

const overlay = "font-mono absolute text-xs px-2 py-[3px] rounded bg-[rgba(4,7,10,0.78)] text-[#EEF3F7]";

/** "Suspicious activity · 98%", "Uncertain · most likely Shooting (31%)", "Not flagged · p = 0.49". */
export function tileLabel(inc: Incident): string {
  const conf = answerConfidence(inc);
  return conf != null ? `${answerLabel(inc)} · ${pct(conf)}` : answerLabel(inc);
}

function Tile({ inc }: { inc: Incident }) {
  const peak = peakOf(inc.timeline);
  const color = SEVERITY_COLOR[inc.severity];
  const label = tileLabel(inc);
  const clock = timelineClock(inc.timeline ?? [], inc.duration_s);
  return (
    <Link
      to={`/incidents/${inc.id}`}
      className={`${PANEL} block no-underline text-inherit overflow-hidden hover:border-cc-activeline focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent`}
      aria-label={`${srcId(inc.id)}, ${inc.severity}, ${label}, ${inc.filename}`}
      data-testid="wall-tile"
    >
      <div className="relative aspect-video bg-cc-frame" style={{ borderBottom: `3px solid ${color}` }}>
        {inc.snapshot_url ? (
          <img
            src={apiUrl(inc.snapshot_url)}
            alt={`Peak frame of ${srcId(inc.id)}`}
            className="absolute inset-0 w-full h-full object-cover"
            loading="lazy"
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center text-[13px] text-[#8FA0B0]">no snapshot</div>
        )}
        <div className={`${overlay} top-2.5 left-2.5`}>{srcId(inc.id)}</div>
        <div className="absolute top-2.5 right-2.5">
          <SeverityTag severity={inc.severity} />
        </div>
        {peak && <div className={`${overlay} bottom-2.5 left-2.5`}>Peak {clock(peak.t_start)}</div>}
      </div>
      <div className="px-4 py-3.5 flex flex-col gap-1">
        <div className="text-[16px] font-semibold text-cc-hi">{label}</div>
        <div className="text-[13px] text-cc-soft [overflow-wrap:anywhere]">{inc.filename}</div>
        <div className="text-[13px] text-cc-dim">
          {formatLocal(inc.timestamp_utc)} · {inc.mode ? MODE_NAME[inc.mode] : "Legacy"}
        </div>
      </div>
    </Link>
  );
}

function Feed({ rows }: { rows: Incident[] }) {
  return (
    <section aria-labelledby="feed-h" className={`${PANEL} px-5 pt-4 pb-2`}>
      <h2 id="feed-h" className={SECTION_TITLE}>
        Incident feed
      </h2>
      <ol className="m-0 p-0 list-none">
        {rows.map((r) => (
          <li key={r.id} className="border-b border-cc-row last:border-b-0">
            <Link
              to={`/incidents/${r.id}`}
              className="grid grid-cols-[4px_minmax(0,1fr)_auto] gap-3 py-3 no-underline text-inherit hover:bg-cc-active focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
              data-testid="feed-item"
            >
              <span className="rounded-sm" style={{ background: SEVERITY_COLOR[r.severity] }} aria-hidden="true" />
              <span>
                <span className="block font-semibold text-cc-hi">{tileLabel(r)}</span>
                <span className="block text-[13px] text-cc-soft [overflow-wrap:anywhere]">
                  {srcId(r.id)} · {r.filename}
                </span>
                <span className="block text-[13px] text-cc-dim">
                  {formatLocal(r.timestamp_utc)} · {r.mode ? MODE_NAME[r.mode] : "Legacy"}
                </span>
              </span>
              <SeverityTag severity={r.severity} solid={false} />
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
    <section aria-labelledby="queue-h" className={`${PANEL} px-5 py-4`} data-testid="queue-box">
      <h2 id="queue-h" className={`${SECTION_TITLE} mb-2`}>
        Analysis queue
      </h2>
      {running ? (
        <div className="mb-2">
          <div className="flex justify-between gap-2 text-cc-hi">
            <span className="truncate">{running.filename}</span>
            <span className="font-mono text-xs text-cc-accent">
              {MODE_LABEL[running.mode]} {pct(running.progress)}
            </span>
          </div>
          <div
            className="h-1.5 bg-cc-track rounded mt-1.5"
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
        <p className="m-0 mb-2 text-cc-soft">{s ? "Idle, no analysis running." : "—"}</p>
      )}
      {!!s?.queue.queued && <p className="m-0 mb-2 font-mono text-xs text-cc-amber">{s.queue.queued} waiting</p>}
      {!!jobs?.length && (
        <ul className="m-0 p-0 list-none flex flex-col gap-1.5 text-[13px]">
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
              <span className={`font-mono text-xs ${JOB_STATUS_COLOR[j.status] ?? "text-cc-dim"}`}>
                {MODE_LABEL[j.mode]} · {j.status.toUpperCase()}
              </span>
            </li>
          ))}
        </ul>
      )}
      <Link
        to="/analyze"
        className="mt-3 inline-flex items-center min-h-[44px] px-4 rounded-lg bg-cc-button text-white font-semibold no-underline hover:brightness-110"
      >
        Analyze footage
      </Link>
    </section>
  );
}

function Legend() {
  return (
    <p className="m-0 text-[13px] text-cc-dim">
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
      <PageTitle aside={data ? `${rows.length} v3 analys${rows.length === 1 ? "is" : "es"} · newest first` : undefined}>Monitoring Wall</PageTitle>
      <div className="flex flex-wrap gap-5 items-start">
        <div className="flex-[999_1_560px] min-w-0 flex flex-col gap-4">
          {isLoading && <p role="status" className="m-0 text-cc-dim">Loading incidents…</p>}
          {isError && <p role="alert" className="m-0 text-cc-red">Could not load incidents from the backend.</p>}
          {data && rows.length === 0 && (
            <section className={`${PANEL} p-5 text-cc-soft`}>
              No v3 analyses yet.{" "}
              <Link to="/analyze" className="text-cc-accent">
                Analyze footage
              </Link>{" "}
              to see incidents here.
            </section>
          )}
          {tiles.length > 0 && (
            <div className="grid gap-5 grid-cols-[repeat(auto-fill,minmax(300px,1fr))]" aria-label="Recent incidents">
              {tiles.map((t) => (
                <Tile key={t.id} inc={t} />
              ))}
            </div>
          )}
          <Legend />
        </div>
        <div className="flex-[1_1_380px] max-w-[440px] min-w-0 flex flex-col gap-5">
          <QueueBox />
          {rows.length > 0 && <Feed rows={rows.slice(0, FEED_COUNT)} />}
        </div>
      </div>
    </>
  );
}
