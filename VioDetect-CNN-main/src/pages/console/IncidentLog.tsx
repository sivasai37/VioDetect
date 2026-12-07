import { useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PageTitle } from "@/components/console/ConsoleLayout";
import { useIncidents } from "@/hooks/useConsole";
import { MODE_LABEL, SEVERITY_COLOR, formatLocal, pct, zoneName } from "@/lib/console";
import { answerConfidence, answerLabel, answerType, srcId } from "@/lib/incident";
import { NO_FILTERS, filterIncidents, type LogFilters } from "@/lib/log";

const PAGE = 25;
const field =
  "min-h-[40px] bg-cc-nav text-cc-hi border border-cc-line2 rounded-md px-2 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent";
const labelCls = "font-mono flex flex-col gap-1 text-[11px] text-cc-dim";
const th = "px-3 py-2.5 border-b border-cc-line font-normal";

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
            ? `${data.length} RECORDS · ${data.length - legacy} v3 · ${legacy} LEGACY · TIMES IN ${zoneName()}`
            : undefined
        }
      >
        Incident Log
      </PageTitle>

      <form
        aria-label="Filters"
        className="flex flex-wrap gap-2.5 items-end bg-cc-panel border border-cc-line rounded-lg p-3"
        onSubmit={(e) => e.preventDefault()}
      >
        <label className={labelCls}>
          SEVERITY
          <select className={`${field} min-w-[130px]`} value={f.severity} onChange={(e) => set({ severity: e.target.value as LogFilters["severity"] })}>
            <option value="all">All</option>
            <option value="CRITICAL">Critical</option>
            <option value="REVIEW">Review</option>
            <option value="CLEAR">Clear</option>
          </select>
        </label>
        <label className={labelCls}>
          MODE
          <select className={`${field} min-w-[130px]`} value={f.mode} onChange={(e) => set({ mode: e.target.value as LogFilters["mode"] })}>
            <option value="all">All</option>
            <option value="fast">Fast</option>
            <option value="accurate">Accurate</option>
            <option value="legacy">Legacy</option>
          </select>
        </label>
        <label className={labelCls}>
          ANSWER TYPE
          <select className={`${field} min-w-[150px]`} value={f.type} onChange={(e) => set({ type: e.target.value as LogFilters["type"] })}>
            <option value="all">All</option>
            <option value="class">Class</option>
            <option value="group">Group</option>
            <option value="uncertain">Uncertain</option>
            <option value="top3_only">Top-3 only (fast)</option>
          </select>
        </label>
        <label className={labelCls}>
          FROM
          <input type="date" className={field} value={f.from} onChange={(e) => set({ from: e.target.value })} />
        </label>
        <label className={labelCls}>
          TO
          <input type="date" className={field} value={f.to} onChange={(e) => set({ to: e.target.value })} />
        </label>
        <label className={`${labelCls} flex-[1_1_200px]`}>
          SEARCH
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
            className="min-h-[40px] px-3 rounded-md border border-[#2F4A60] bg-transparent text-[#B5E1FA]"
          >
            Clear filters
          </button>
        )}
      </form>

      {isLoading && <p role="status" className="m-0 text-cc-dim">Loading…</p>}
      {isError && <p role="alert" className="m-0 text-cc-red">Could not load the Incident Log from the backend.</p>}

      {data && (
        <div className="overflow-x-auto bg-cc-panel border border-cc-line rounded-lg">
          <table className="w-full border-collapse min-w-[860px]">
            <caption className="sr-only">Incidents, newest first. Select a row to open its incident page.</caption>
            <thead>
              <tr className="font-mono text-[11px] text-cc-dim text-left">
                <th scope="col" className={th}>SEVERITY</th>
                <th scope="col" className={th}>ID</th>
                <th scope="col" className={th}>TIME</th>
                <th scope="col" className={th}>SOURCE</th>
                <th scope="col" className={th}>MODE</th>
                <th scope="col" className={th}>ANSWER</th>
                <th scope="col" className={th}>TYPE</th>
                <th scope="col" className={`${th} text-right`}>CONF.</th>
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
                    <td className="px-3 py-[9px]">
                      <span className="font-mono text-[11px] font-bold" style={{ color: SEVERITY_COLOR[r.severity] }}>
                        ■ {r.severity}
                      </span>
                    </td>
                    <td className="font-mono px-3 py-[9px]">
                      <Link to={`/incidents/${r.id}`} onClick={(e) => e.stopPropagation()} className="text-cc-accent">
                        {srcId(r.id)}
                      </Link>
                    </td>
                    <td className="font-mono px-3 py-[9px] text-cc-soft whitespace-nowrap">{formatLocal(r.timestamp_utc)}</td>
                    <td className="px-3 py-[9px] text-cc-hi max-w-[260px] truncate">{r.filename}</td>
                    <td className="font-mono px-3 py-[9px] text-[11px]">
                      {r.legacy ? (
                        <span className="text-cc-dim border border-cc-line2 px-1.5 rounded-[3px]">LEGACY</span>
                      ) : (
                        <span className="text-[#9FC6DE]">{r.mode ? MODE_LABEL[r.mode] : ""}</span>
                      )}
                    </td>
                    <td className="px-3 py-[9px] text-cc-hi">{answerLabel(r)}</td>
                    <td className="font-mono px-3 py-[9px] text-[11px] text-cc-dim">{answerType(r)}</td>
                    <td className="font-mono px-3 py-[9px] text-right">{conf == null ? "—" : pct(conf)}</td>
                  </tr>
                );
              })}
              {shown.length === 0 && (
                <tr>
                  <td colSpan={8} className="px-3 py-4 text-cc-dim">
                    No incidents match these filters.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      {data && (
        <nav aria-label="Pages" className="font-mono flex justify-between flex-wrap gap-2 text-xs text-cc-dim">
          <span data-testid="log-count">
            {rows.length === 0
              ? "0 matching"
              : `Showing ${cur * PAGE + 1}–${cur * PAGE + shown.length} of ${rows.length}${filtered ? " matching" : ""}`}
          </span>
          <span className="flex gap-3">
            <button type="button" disabled={cur === 0} onClick={() => setPage(cur - 1)} className="text-cc-accent disabled:text-cc-faint bg-transparent border-0 min-h-[32px]">
              ‹ Prev
            </button>
            <span>
              {cur + 1} / {pages}
            </span>
            <button type="button" disabled={cur >= pages - 1} onClick={() => setPage(cur + 1)} className="text-cc-accent disabled:text-cc-faint bg-transparent border-0 min-h-[32px]">
              Next ›
            </button>
          </span>
        </nav>
      )}
    </>
  );
}
