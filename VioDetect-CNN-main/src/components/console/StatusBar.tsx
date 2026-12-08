import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useSystemStatus } from "@/hooks/useConsole";
import { useTheme } from "@/context/ThemeContext";
import {
  accurateState,
  alertSummary,
  channelBadges,
  fmtThreshold,
  formatLocal,
  gpuCardText,
  gpuText,
  queueText,
  thresholdFor,
  zoneName,
  type Tone,
} from "@/lib/console";
import type { SystemStatus } from "@/types/console";

// Phase 8.6: one row of chips. Thresholds, model memory and channel reasons live in tooltips and in the
// "System details" panel, so the bar itself stays short.

const TONE: Record<Tone, string> = { ok: "text-cc-green", warn: "text-cc-amber", off: "text-cc-dim" };
const CHIP = "inline-flex items-center gap-2 h-8 px-3 rounded-full bg-cc-chip text-cc-soft whitespace-nowrap";

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 15000);
    return () => clearInterval(t);
  }, []);
  return (
    <time dateTime={now.toISOString()} className="font-mono text-[13px] text-cc-hi" data-testid="clock">
      {formatLocal(now.toISOString())} {zoneName(now)}
    </time>
  );
}

function ModelsChip({ s }: { s: SystemStatus }) {
  const fast = s.modes.fast;
  const acc = accurateState(s.modes.accurate);
  const fastThr = `flags at p ≥ ${fmtThreshold(thresholdFor(s, "fast"))}`;
  const accThr = `flags at p ≥ ${fmtThreshold(thresholdFor(s, "accurate"))}`;
  return (
    <span className={CHIP} data-testid="models">
      <span title={`Fast ${fast?.loaded ? "loaded" : "not loaded"}, ${fastThr}`} data-testid="fast-badge">
        Fast <span className={fast?.loaded ? "text-cc-green" : "text-cc-dim"} aria-hidden="true">{fast?.loaded ? "●" : "○"}</span>
        <span className="sr-only">{fast?.loaded ? "loaded" : "not loaded"}</span>
      </span>
      <span className="text-cc-line2" aria-hidden="true">|</span>
      <span title={acc.title ? `${accThr}. ${acc.title}` : accThr} data-testid="accurate-badge">
        Accurate{" "}
        <span className={s.modes.accurate?.loaded ? "text-cc-green" : "text-cc-dim"} aria-hidden="true">
          {s.modes.accurate?.loaded ? "●" : "○"}
        </span>
        <span className="sr-only">{acc.badge}</span>
      </span>
    </span>
  );
}

function AlertsChip({ s }: { s: SystemStatus }) {
  const a = alertSummary(s);
  return (
    <span className={CHIP} title={channelBadges(s).map((b) => b.label).join(" · ")} data-testid="alerts">
      Alerts
      {a.paused ? (
        <span className="text-cc-amber">paused ⚠</span>
      ) : (
        <>
          {a.ok > 0 && <span className="text-cc-green">{a.ok} ✓</span>}
          {a.warn > 0 && <span className="text-cc-amber">{a.warn} ⚠</span>}
          {a.ok + a.warn === 0 && <span className="text-cc-dim">all off</span>}
        </>
      )}
    </span>
  );
}

function Details({ s, onClose }: { s: SystemStatus; onClose: () => void }) {
  const acc = accurateState(s.modes.accurate);
  const h = "m-0 mb-1.5 text-[13px] font-semibold text-cc-dim";
  return (
    <section
      id="system-details"
      aria-label="System details"
      data-testid="system-details"
      className="absolute z-30 top-[calc(100%+6px)] left-5 right-5 sm:left-auto sm:right-auto sm:ml-[200px] max-w-[600px] bg-cc-panel border border-cc-line2 rounded-[10px] p-5 shadow-[0_8px_24px_rgba(0,0,0,0.25)] grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-4 text-cc-text"
    >
      <div>
        <h2 className={h}>Models</h2>
        <div className="text-cc-hi">Fast · {s.modes.fast?.loaded ? "loaded" : "not loaded"}</div>
        <div className="text-[13px] text-cc-soft">flags at p ≥ {fmtThreshold(thresholdFor(s, "fast"))}</div>
        <div className="text-cc-hi mt-2" data-testid="accurate-state">{acc.badge.replace(/^ACCURATE/, "Accurate ·")}</div>
        <div className="text-[13px] text-cc-soft">
          flags at p ≥ {fmtThreshold(thresholdFor(s, "accurate"))}
          {acc.title ? `. ${acc.title}` : ""}
        </div>
      </div>
      <div>
        <h2 className={h}>GPU memory</h2>
        <div className="font-mono text-[13px] text-cc-hi">{gpuText(s.gpu) ?? `device ${(s.device || "cpu").toUpperCase()}`}</div>
        {s.gpu && <div className="text-[13px] text-cc-soft">The card total includes the CUDA runtime, not only the models.</div>}
        <h2 className={`${h} mt-3`}>Queue</h2>
        <div className="text-cc-hi">{queueText(s)}</div>
      </div>
      <div className="sm:col-span-2">
        <h2 className={h}>Alert channels</h2>
        <ul className="m-0 p-0 list-none flex flex-col gap-1 text-[13px]">
          {channelBadges(s).map((b) => (
            <li key={b.label} className={TONE[b.tone]}>
              {b.tone === "ok" ? "✓" : b.tone === "warn" ? "⚠" : "○"} {b.label}
            </li>
          ))}
        </ul>
        <Link to="/alerts" onClick={onClose} className="inline-block mt-2 text-[13px] text-cc-accent">
          Alert Configuration →
        </Link>
      </div>
    </section>
  );
}

function ThemeButton() {
  const { theme, toggleTheme } = useTheme();
  const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";
  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={label}
      title={label}
      data-testid="theme-toggle"
      className="w-10 h-10 rounded-full border border-cc-line2 bg-transparent text-cc-hi inline-flex items-center justify-center cursor-pointer hover:bg-cc-active focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
    >
      {theme === "dark" ? (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      ) : (
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
          <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z" />
        </svg>
      )}
    </button>
  );
}

export function StatusBar() {
  const { data: s, isError, isLoading } = useSystemStatus();
  const online = !!s && !isError;
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLElement>(null);

  useEffect(() => {
    if (!open) return;
    const key = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    const click = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener("keydown", key);
    document.addEventListener("mousedown", click);
    return () => {
      document.removeEventListener("keydown", key);
      document.removeEventListener("mousedown", click);
    };
  }, [open]);

  return (
    <header
      ref={ref}
      className="print:hidden relative flex flex-wrap items-center gap-2 px-5 py-2.5 bg-cc-panel border-b border-cc-line text-[14px]"
      aria-label="System status"
    >
      <Link to="/" className="flex items-center gap-2.5 mr-3 font-bold text-[15px] text-cc-hi no-underline">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="text-cc-accent" aria-hidden="true">
          <path d="M3 7h12l3-3v16l-3-3H3z" />
          <circle cx="9" cy="12" r="2" />
        </svg>
        VioDetect
      </Link>

      <span className={`${CHIP} font-semibold`} data-testid="system-state">
        <span
          className={`w-2 h-2 rounded-full ${online ? "bg-cc-green" : isLoading ? "bg-cc-dim" : "bg-cc-red"}`}
          aria-hidden="true"
        />
        <span className={online ? "text-cc-green" : isLoading ? "text-cc-dim" : "text-cc-red"}>
          {online ? "Online" : isLoading ? "Connecting…" : "Backend offline"}
        </span>
      </span>

      {online && s && (
        <>
          <ModelsChip s={s} />
          <span className={`${CHIP} font-mono text-[13px]`} title={gpuText(s.gpu) ?? undefined} data-testid="gpu">
            {gpuCardText(s.gpu) ?? `Device ${(s.device || "cpu").toUpperCase()}`}
          </span>
          <span className={CHIP} data-testid="queue">
            Queue {queueText(s)}
          </span>
          <AlertsChip s={s} />
          <button
            type="button"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            aria-controls="system-details"
            className="h-8 px-3 rounded-full border border-cc-line2 bg-transparent text-cc-accent cursor-pointer hover:bg-cc-active focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
          >
            System details {open ? "▴" : "▾"}
          </button>
          {open && <Details s={s} onClose={() => setOpen(false)} />}
        </>
      )}
      <span className="ml-auto flex items-center gap-3">
        <Clock />
        <ThemeButton />
      </span>
    </header>
  );
}
