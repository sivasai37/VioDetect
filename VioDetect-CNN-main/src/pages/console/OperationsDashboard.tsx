import { useMemo } from "react";
import { PageTitle } from "@/components/console/ConsoleLayout";
import { useIncidents, useTiming } from "@/hooks/useConsole";
import { SEVERITY_COLOR, zoneName } from "@/lib/console";
import { dashboardCounts, type Count } from "@/lib/log";
import type { Severity, TimingStats } from "@/types/console";

// Every number on this page is computed from GET /history (lib/log.ts dashboardCounts) or GET /api/v3/timing
// (backend/services/timing_service.py). Nothing is typed by hand.

const s1 = (s: number | null) => (s == null ? "—" : s >= 100 ? `${Math.round(s)} s` : `${s.toFixed(1)} s`);

/** A tile value is a number ("12.9 s", "64", "—") or words ("no warm run yet"); words get a smaller font (8.5 item 5). */
export const isNumericValue = (v: string) => /^(\d|—$)/.test(v);

function Tile({ title, value, note, testId }: { title: string; value: string; note: string; testId: string }) {
  const numeric = isNumericValue(value);
  return (
    <div className="flex-[1_1_200px] bg-cc-panel border border-cc-line rounded-lg px-4 py-3" data-testid={testId}>
      <div className="font-mono text-[11px] text-cc-dim tracking-[0.06em]">{title}</div>
      <div
        className={numeric ? "font-mono text-[26px] text-cc-hi mt-0.5" : "text-[15px] leading-snug text-cc-soft mt-2 mb-1.5"}
        data-testid={`${testId}-value`}
      >
        {value}
      </div>
      <div className="text-xs text-cc-soft">{note}</div>
    </div>
  );
}

/** One-series horizontal bars: label | bar | value. Text in text colours; the bar carries the colour. */
function Bars({ rows, color = "#7CC8F2", unit = "", colorOf }: {
  rows: Count[];
  color?: string;
  unit?: string;
  colorOf?: (key: string) => string;
}) {
  const max = Math.max(1, ...rows.map((r) => r.n));
  return (
    <div className="flex flex-col gap-[6px]" role="list">
      {rows.map((r) => (
        <div
          key={r.key}
          role="listitem"
          className="grid grid-cols-[minmax(90px,150px)_1fr_40px] gap-2.5 items-center"
          title={`${r.label}: ${r.n}${unit}`}
        >
          <span className="text-cc-soft truncate">{r.label}</span>
          <span className="h-2.5 bg-[#16222D] rounded-[4px]" aria-hidden="true">
            {r.n > 0 && (
              <span
                className="block h-2.5 rounded-[4px]"
                style={{ width: `${(r.n / max) * 100}%`, minWidth: 4, background: colorOf?.(r.key) ?? color }}
              />
            )}
          </span>
          <span className="font-mono text-right text-cc-hi">{r.n}</span>
        </div>
      ))}
    </div>
  );
}

function Panel({ title, children, rows, note }: { title: string; children: React.ReactNode; rows: Count[]; note?: string }) {
  return (
    <section aria-label={title} className="flex-[1_1_380px] min-w-0 bg-cc-panel border border-cc-line rounded-lg p-3.5 flex flex-col gap-3">
      <h2 className="font-mono m-0 text-xs text-cc-dim tracking-[0.06em]">{title}</h2>
      {children}
      {note && <p className="m-0 text-[11px] text-cc-faint">{note}</p>}
      <details className="text-xs text-cc-dim">
        <summary className="cursor-pointer">Table view</summary>
        <table className="mt-2 border-collapse">
          <tbody>
            {rows.map((r) => (
              <tr key={r.key}>
                <th scope="row" className="text-left font-normal pr-4 py-0.5">
                  {r.label}
                </th>
                <td className="font-mono text-right text-cc-hi">{r.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </section>
  );
}

export function timingTiles(t: TimingStats | undefined) {
  if (!t) return { fast: { value: "—", note: "" }, accurate: { value: "—", note: "" } };
  const one = (m: "fast" | "accurate") => {
    const x = t[m];
    const parts: string[] = [];
    if (x.warm.n) parts.push(`median of ${x.warm.n} run${x.warm.n > 1 ? "s" : ""} (${s1(x.warm.min_s)}–${s1(x.warm.max_s)})`);
    if (x.cold.n)
      parts.push(
        `${x.cold.n} ${m === "fast" ? "before the warm-up fix" : "incl. model load"}: ${
          x.cold.n === 1 ? s1(x.cold.min_s) : `${s1(x.cold.min_s)}–${s1(x.cold.max_s)}`
        }, not in the median`,
      );
    if (x.unknown.n) parts.push(`${x.unknown.n} earlier, load not recorded`);
    return { value: x.warm.n ? s1(x.warm.median_s) : "no warm run yet", note: parts.join(" · ") || "no runs on record" };
  };
  return { fast: one("fast"), accurate: one("accurate") };
}

export function OperationsDashboard() {
  const { data, isLoading, isError } = useIncidents();
  const { data: timing } = useTiming();
  const c = useMemo(() => (data ? dashboardCounts(data) : null), [data]);
  const tt = timingTiles(timing);
  const sevRows: Count[] = c
    ? (["CRITICAL", "REVIEW", "CLEAR"] as Severity[]).map((s) => ({ key: s, label: s, n: c.severity[s].all }))
    : [];

  return (
    <>
      <PageTitle aside="COUNTED FROM THE INCIDENT LOG · NO ESTIMATES">Operations Dashboard</PageTitle>
      {isLoading && <p role="status" className="m-0 text-cc-dim">Loading…</p>}
      {isError && <p role="alert" className="m-0 text-cc-red">Could not load the records from the backend.</p>}
      {c && (
        <>
          <div className="flex flex-wrap gap-3">
            <Tile testId="kpi-records" title="RECORDS" value={String(c.total)} note={`${c.v3} v3 · ${c.legacy} legacy CNN`} />
            <Tile
              testId="kpi-critical"
              title="CRITICAL"
              value={String(c.severity.CRITICAL.all)}
              note={`${c.severity.CRITICAL.v3} v3 · ${c.severity.CRITICAL.legacy} legacy`}
            />
            <Tile testId="kpi-fast" title="FAST · TYPICAL TIME" value={tt.fast.value} note={tt.fast.note} />
            <Tile testId="kpi-accurate" title="ACCURATE · TYPICAL TIME" value={tt.accurate.value} note={tt.accurate.note} />
          </div>

          <div className="flex flex-wrap gap-3">
            <Panel title={`SEVERITY · ALL ${c.total} RECORDS`} rows={sevRows}>
              <Bars rows={sevRows} colorOf={(k) => SEVERITY_COLOR[k as Severity]} />
            </Panel>
            <Panel
              title={`RECORDS PER DAY (${zoneName()})`}
              rows={c.perDay.map((d) => ({ ...d, label: `${d.label}${c.perDayV3[d.key] ? ` (${c.perDayV3[d.key]} v3)` : ""}` }))}
            >
              <Bars rows={c.perDay.map((d) => ({ ...d, label: `${d.label}${c.perDayV3[d.key] ? ` · ${c.perDayV3[d.key]} v3` : ""}` }))} />
            </Panel>
            <Panel title={`v3 ANALYSES · MODE (${c.v3})`} rows={c.byMode}>
              <Bars rows={c.byMode} />
            </Panel>
            <Panel title="v3 ANALYSES · ANSWER TYPE" rows={c.byType}>
              <Bars rows={c.byType} />
            </Panel>
            <Panel
              title="v3 ANALYSES · TOP-1 CLASS"
              rows={c.topClass}
              note={`Fast mode stores its top-1 class but does not claim it.${
                c.fastNormalFirstButFlagged
                  ? ` ${c.fastNormalFirstButFlagged} fast analys${c.fastNormalFirstButFlagged > 1 ? "es" : "is"} ranked NormalVideos first yet ${c.fastNormalFirstButFlagged > 1 ? "were" : "was"} flagged violent.`
                  : ""
              }`}
            >
              {c.topClass.length ? <Bars rows={c.topClass} /> : <p className="m-0 text-cc-dim">No v3 analyses yet.</p>}
            </Panel>
          </div>
        </>
      )}
    </>
  );
}
