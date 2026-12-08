import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { OUTLINE_BTN, PANEL, PageTitle } from "@/components/console/ConsoleLayout";
import { useIncidents } from "@/hooks/useConsole";
import { MODE_NAME, SEVERITY_COLOR, formatLocal, pct, zoneName } from "@/lib/console";
import { answerConfidence, answerLabel, answerType, srcId } from "@/lib/incident";
import { NO_FILTERS, filterIncidents, type LogFilters } from "@/lib/log";

const PAGE = 25;
const field =
  "min-h-[40px] bg-cc-nav text-cc-hi border border-cc-line2 rounded-md px-2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent";
const labelCls = "flex flex-col gap-1.5 text-[13px] font-semibold text-cc-dim";
const th = "px-4 py-3 border-b border-cc-line font-semibold";

export function IncidentLog() {
  const { data, isLoading, isError } = useIncidents();
  const [f, setF] = useState<LogFilters>(NO_FILTERS);
  const [page, setPage] = useState(0);
  const navigate = useNavigate();
  const rows = useMemo(() => filterIncidents(data ?? [], f), [data, f]);
  const pages = Math.max(1, Math.ceil(rows.length / PAGE));
  const cur = Math.min(page, pages - 1);
  const shown = rows.slice(cur * PAGE, cur * PAGE + PAGE);
  const legacy = (data ?? []).filter((r) => r.legacy).length;
  const set = (patch: Partial<LogFilters>) => {
    setF((old) => ({ ...old, ...patch }));
    setPage(0);
  };
  const filtered = JSON.stringify(f) !== JSON.stringify(NO_FILTERS);

  return (
    <>
      <PageTitle
        aside={
          data
            ? `${data.length} records · ${data.length - legacy} v3 · ${legacy} legacy · times in ${zoneName()}`
            : undefined
        }
      >
        Incident Log
      </PageTitle>

      <form
        aria-label="Filters"
        className={`${PANEL} flex flex-wrap gap-4 items-end p-5`}
        onSubmit={(e) => e.preventDefault()}
      >
        <label className={labelCls}>
          Severity
          <select className={`${field} min-w-[130px]`} value={f.severity} onChange={(e) => set({ severity: e.target.value as LogFilters["severity"] })}>
            <option value="all">All</option>
            <option value="CRITICAL">Critical</option>
            <option value="REVIEW">Review</option>
            <option value="CLEAR">Clear</option>
          </select>
        </label>
        <label className={labelCls}>
          Mode
          <select className={`${field} min-w-[130px]`} value={f.mode} onChange={(e) => set({ mode: e.target.value as LogFilters["mode"] })}>
            <option value="all">All</option>
            <option value="fast">Fast</option>
            <option value="accurate">Accurate</option>
            <option value="legacy">Legacy</option>
          </select>
        </label>
        <label className={labelCls}>
          Answer type
          <select className={`${field} min-w-[150px]`} value={f.type} onChange={(e) => set({ type: e.target.value as LogFilters["type"] })}>
            <option value="all">All</option>
            <option value="class">Class</option>
            <option value="group">Group</option>
            <option value="uncertain">Uncertain</option>
            <option value="top3_only">Top-3 only (fast)</option>
          </select>
        </label>
        <label className={labelCls}>
          From
          <input type="date" className={field} value={f.from} onChange={(e) => set({ from: e.target.value })} />
        </label>
        <label className={labelCls}>
          To
          <input type="date" className={field} value={f.to} onChange={(e) => set({ to: e.target.value })} />
        </label>
        <label className={`${labelCls} flex-[1_1_200px]`}>
          Search
          <input
            type="search"
            placeholder="file name or class"
            className={field}
            value={f.q}
            onChange={(e) => set({ q: e.target.value })}
          />
        </label>
        {filtered && (
          <button
            type="button"
            onClick={() => set(NO_FILTERS)}
            className={OUTLINE_BTN}
          >
            Clear filters
          </button>
        )}
      </form>

      {isLoading && <p role="status" className="m-0 text-cc-dim">Loading…</p>}
      {isError && <p role="alert" className="m-0 text-cc-red">Could not load the Incident Log from the backend.</p>}

      {data && (
        <div className={`${PANEL} overflow-x-auto`}>
          <table className="w-full border-collapse min-w-[860px]">
            <caption className="sr-only">Incidents, newest first. Select a row to open its incident page.</caption>
            <thead>
              <tr className="text-[13px] text-cc-dim text-left">
                <th scope="col" className={th}>Severity</th>
                <th scope="col" className={th}>ID</th>
                <th scope="col" className={th}>Time</th>
                <th scope="col" className={th}>Source</th>
                <th scope="col" className={th}>Mode</th>
                <th scope="col" className={th}>Answer</th>
                <th scope="col" className={th}>Type</th>
                <th scope="col" className={`${th} text-right`}>Conf.</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((r) => {
                const conf = answerConfidence(r);
                return (
                  <tr
                    key={r.id}
                    className="border-b border-cc-row last:border-b-0 hover:bg-cc-active cursor-pointer"
                    onClick={() => navigate(`/incidents/${r.id}`)}
                    data-testid="log-row"
                  >
                    <td className="px-4 py-3">
                      <span className="font-mono text-xs font-bold" style={{ color: SEVERITY_COLOR[r.severity] }}>
                        ■ {r.severity}
                      </span>
                    </td>
                    <td className="font-mono px-4 py-3">
                      <Link to={`/incidents/${r.id}`} onClick={(e) => e.stopPropagation()} className="text-cc-accent">
                        {srcId(r.id)}
                      </Link>
                    </td>
                    <td className="font-mono px-4 py-3 text-cc-soft whitespace-nowrap">{formatLocal(r.timestamp_utc)}</td>
                    <td className="px-4 py-3 text-cc-hi max-w-[280px] [overflow-wrap:anywhere]">{r.filename}</td>
                    <td className="font-mono px-4 py-3 text-xs">
                      {r.legacy ? (
                        <span className="text-cc-dim border border-cc-line2 px-1.5 rounded-[3px]">LEGACY</span>
                      ) : (
                        <span className="text-cc-modetag">{r.mode ? MODE_NAME[r.mode] : ""}</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-cc-hi">{answerLabel(r)}</td>
                    <td className="font-mono px-4 py-3 text-xs text-cc-dim">{answerType(r)}</td>
                    <td className="font-mono px-4 py-3 text-right">{conf == null ? "—" : pct(conf)}</td>
                  </tr>
                );
              })}
              {shown.length === 0 && (
                <tr>
                  <td colSpan={8} className="px-4 py-5 text-cc-dim">
                    No incidents match these filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {data && (
        <nav aria-label="Pages" className="flex justify-between items-center flex-wrap gap-2 text-[13px] text-cc-dim">
          <span data-testid="log-count">
            {rows.length === 0
              ? "0 matching"
              : `Showing ${cur * PAGE + 1}–${cur * PAGE + shown.length} of ${rows.length}${filtered ? " matching" : ""}`}
          </span>
          <span className="flex gap-3">
            <button type="button" disabled={cur === 0} onClick={() => setPage(cur - 1)} className="text-cc-accent disabled:text-cc-faint bg-transparent border-0 min-h-[40px] px-2">
              ‹ Prev
            </button>
            <span>
              {cur + 1} / {pages}
            </span>
            <button type="button" disabled={cur >= pages - 1} onClick={() => setPage(cur + 1)} className="text-cc-accent disabled:text-cc-faint bg-transparent border-0 min-h-[40px] px-2">
              Next ›
            </button>
          </span>
        </nav>
      )}
    </>
  );
}
