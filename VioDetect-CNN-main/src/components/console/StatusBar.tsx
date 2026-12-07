import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { useSystemStatus } from "@/hooks/useConsole";
import { accurateState, channelBadges, fmtThreshold, gpuText, formatLocal, queueText, thresholdFor, zoneName, type Tone } from "@/lib/console";
import type { Mode, SystemStatus } from "@/types/console";

const TONE: Record<Tone, string> = { ok: "text-cc-green", warn: "text-cc-amber", off: "text-cc-dim" };

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 15000);
    return () => clearInterval(t);
  }, []);
  return (
    <time dateTime={now.toISOString()} className="ml-auto text-cc-hi" data-testid="clock">
      {formatLocal(now.toISOString())} {zoneName(now)}
    </time>
  );
}

function ModeBadge({ s, mode }: { s: SystemStatus; mode: Mode }) {
  const m = s.modes[mode];
  const name = mode === "fast" ? "FAST" : "ACCURATE";
  const thr = `flags at p ≥ ${fmtThreshold(thresholdFor(s, mode))}`;
  if (mode === "accurate") {
    const a = accurateState(m);
    return (
      <span className={m?.loaded ? "text-cc-green" : "text-cc-dim"} title={a.title ? `${thr}. ${a.title}` : thr} data-testid="accurate-badge">
        {m?.loaded ? "●" : "○"} {a.badge}
      </span>
    );
  }
  if (m?.loaded)
    return (
      <span className="text-cc-green" title={thr}>
        ● {name} loaded
      </span>
    );
  return (
    <span className="text-cc-dim" title={thr}>
      ○ {name} not loaded
    </span>
  );
}

export function StatusBar() {
  const { data: s, isError, isLoading } = useSystemStatus();
  const online = !!s && !isError;

  return (
    <header
      className="print:hidden font-mono flex flex-wrap items-center gap-x-[22px] gap-y-2 px-[18px] py-2.5 bg-cc-panel border-b border-cc-line text-xs text-cc-dim"
      aria-label="System status"
    >
      <Link to="/" className="flex items-center gap-2.5 font-bold tracking-[0.12em] text-[13px] text-cc-hi no-underline">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#7CC8F2" strokeWidth="2" aria-hidden="true">
          <path d="M3 7h12l3-3v16l-3-3H3z" />
          <circle cx="9" cy="12" r="2" />
        </svg>
        VIODETECT // CONTROL ROOM
      </Link>

      <div className="flex items-center gap-1.5" data-testid="system-state">
        <span
          className={`w-2 h-2 rounded-full ${online ? "bg-cc-green" : isLoading ? "bg-cc-dim" : "bg-cc-red"}`}
          aria-hidden="true"
        />
        <span className={online ? "text-cc-green" : isLoading ? "text-cc-dim" : "text-cc-red"}>
          {online ? "SYSTEM ONLINE" : isLoading ? "CONNECTING…" : "BACKEND OFFLINE"}
        </span>
      </div>

      {online && s && (
        <>
          <div className="flex flex-wrap gap-2" data-testid="models">
            MODELS <ModeBadge s={s} mode="fast" /> <ModeBadge s={s} mode="accurate" />
          </div>
          <div data-testid="gpu">
            {s.gpu ? (
              <span title="models = memory held by the loaded models; GPU = the whole card, incl. the CUDA runtime">
                {gpuText(s.gpu)}
              </span>
            ) : (
              <>DEVICE <span className="text-cc-hi">{(s.device || "cpu").toUpperCase()}</span></>
            )}
          </div>
          <div data-testid="queue">
            QUEUE <span className="text-cc-hi">{queueText(s)}</span>
          </div>
          <div className="flex flex-wrap gap-2.5" data-testid="alerts">
            ALERTS
            {channelBadges(s).map((b) => (
              <span key={b.label} className={TONE[b.tone]}>
                {b.label}
              </span>
            ))}
          </div>
        </>
      )}
      <Clock />
    </header>
  );
}
