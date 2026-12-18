import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { OUTLINE_BTN, PANEL, PageTitle, SECTION_TITLE } from "@/components/console/ConsoleLayout";
import { consoleApi } from "@/api/consoleApi";
import { useSystemStatus } from "@/hooks/useConsole";
import { useLiveFeed, type LiveKind } from "@/hooks/useLiveFeed";
import { SEVERITY_COLOR, fmtThreshold, pct } from "@/lib/console";
import { srcId } from "@/lib/incident";
import { FRAME_H, FRAME_W, HIDDEN_TEXT, HISTORY, HONEST_NOTE, MIN_TICK_FRAMES, INTERVALS, SOURCE_RE, chartPoints, median, type Tick } from "@/lib/live";
import type { SimVideo, SystemStatus } from "@/types/console";

// Phase 9.4: Live Camera. docs/v3_phase9_live_plan.md (decisions 1-9, caveat C, 9.4b scene bias).

const overlay = "font-mono absolute text-xs px-2 py-[3px] rounded bg-[rgba(4,7,10,0.78)] text-[#EEF3F7]";
const DEFAULT_NAME: Record<LiveKind, string> = { webcam: "WEBCAM-1", sim: "SIM-1" };
const secs = (s: number | null | undefined) => (s == null ? "—" : `${s.toFixed(1)} s`);

function thresholdText(s: SystemStatus | undefined, last: { threshold: number; threshold_fitted: boolean } | null) {
  const thr = last?.threshold ?? s?.live?.threshold ?? undefined;
  const fitted = last ? last.threshold_fitted : s?.live?.threshold_fitted;
  if (thr == null) return "Live threshold: —";
  return fitted
    ? `Live threshold ${fmtThreshold(thr)} (fitted on 16-s windows of validation videos, 95 % of crime videos caught)`
    : `Threshold ${fmtThreshold(thr)} (fast-mode threshold; live threshold not yet fitted)`;
}

function Tabs({ tab, onTab, disabled }: { tab: LiveKind; onTab: (k: LiveKind) => void; disabled: boolean }) {
  const items: [LiveKind, string][] = [["webcam", "Webcam"], ["sim", "Simulated CCTV feed"]];
  return (
    <div role="tablist" aria-label="Live source" className="flex gap-2">
      {items.map(([k, label]) => (
        <button
          key={k}
          role="tab"
          aria-selected={tab === k}
          aria-controls="live-panel"
          disabled={disabled && tab !== k}
          onClick={() => onTab(k)}
          className={`min-h-[44px] px-4 rounded-lg border font-[inherit] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent ${
            tab === k ? "bg-cc-active border-cc-activeline text-cc-hi font-semibold" : "border-cc-line text-cc-soft hover:text-cc-hi"
          }`}
        >
          {label}
        </button>
      ))}
    </div>
  );
}

function PChart({ ticks, threshold }: { ticks: Tick[]; threshold: number | undefined }) {
  const W = 400;
  const H = 120;
  const ps = ticks.map((t) => t.p);
  const step = W / (HISTORY - 1);
  const x0 = W - step * (ps.length - 1);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[120px]" role="img" aria-label={`p of the last ${ticks.length} ticks`} data-testid="p-chart">
      <rect x="0" y="0" width={W} height={H} fill="var(--cc-frame)" rx="6" />
      {threshold != null && (
        <line x1="0" x2={W} y1={(1 - threshold) * H} y2={(1 - threshold) * H} stroke="#F5B341" strokeDasharray="4 4" strokeWidth="1" />
      )}
      {ps.length > 1 && <polyline points={chartPoints(ps, W, H)} fill="none" stroke="#7CC8F2" strokeWidth="2" />}
      {ticks.map((t, i) => (
        <circle key={t.at} cx={x0 + i * step} cy={(1 - t.p) * H} r="3.5" fill={t.flagged ? SEVERITY_COLOR.CRITICAL : SEVERITY_COLOR.CLEAR} />
      ))}
    </svg>
  );
}

export function LiveCamera() {
  const { data: status } = useSystemStatus();
  const [tab, setTab] = useState<LiveKind>("webcam");
  const [name, setName] = useState(DEFAULT_NAME.webcam);
  const [intervalMs, setIntervalMs] = useState<number>(INTERVALS[0].ms);
  const [simId, setSimId] = useState<string>("");
  const [camError, setCamError] = useState<string | null>(null);
  const video = useRef<HTMLVideoElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const sims = useQuery({ queryKey: ["sim-videos"], queryFn: consoleApi.simVideos, enabled: tab === "sim" });
  const sim: SimVideo | undefined = sims.data?.find((v) => v.id === simId);

  const feed = useLiveFeed({
    kind: tab, source: name, intervalMs, simVideoId: simId || undefined, pausedReason: status?.live?.busy ?? null,
  });

  useEffect(() => {
    if (!simId && sims.data?.length) setSimId(sims.data[0].id);
  }, [sims.data, simId]);

  const release = () => {
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    const v = video.current;
    if (v) {
      v.pause();
      v.srcObject = null;
    }
  };
  const stopAll = () => {
    feed.stop();
    release();
  };
  useEffect(() => release, []); // leaving the page releases the camera (the hook drops the buffer)

  const start = async () => {
    setCamError(null);
    feed.reset();
    const v = video.current;
    if (!v) return;
    try {
      if (tab === "webcam") {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser cannot open a camera here (needs localhost or HTTPS).");
        const s = await navigator.mediaDevices.getUserMedia({ video: { width: FRAME_W, height: FRAME_H }, audio: false });
        stream.current = s;
        v.srcObject = s;
      } else {
        v.srcObject = null;
        v.src = consoleApi.simVideoUrl(simId);
        v.currentTime = 0;
      }
      await v.play();
      feed.start(v);
    } catch (e) {
      release();
      setCamError(e instanceof Error ? e.message : String(e));
    }
  };

  const switchTab = (k: LiveKind) => {
    if (k === tab) return;
    stopAll();
    feed.reset();
    setTab(k);
    setName(DEFAULT_NAME[k]);
    setCamError(null);
  };

  const nameOk = SOURCE_RE.test(name);
  const canStart = nameOk && !feed.running && (tab === "webcam" || !!simId) && !!status?.live;
  const last = feed.last;
  const flagged = !!last?.flagged;
  const thr = last?.threshold ?? status?.live?.threshold ?? undefined;
  const cap = feed.ticks.map((t) => t.captureToResultS);
  const srv = feed.ticks.map((t) => t.serverS).filter((x): x is number => x != null);
  const lastTick = feed.ticks[feed.ticks.length - 1];
  const fr = feed.ticks.map((t) => t.frames);
  const framesText = (t: Tick | undefined) =>
    t ? `${t.frames}${t.windowS ? ` (${(t.frames / t.windowS).toFixed(1)} fps)` : ""}` : "—";

  return (
    <div className="flex flex-col gap-5 max-w-[1120px]">
      <PageTitle aside="Fast mode only · one 16-s window per tick">Live Camera</PageTitle>

      <div role="note" className="rounded-[10px] border border-cc-amber bg-cc-panel px-5 py-3.5" data-testid="honest-note">
        <div className="font-semibold text-cc-amber">{HONEST_NOTE}</div>
        <div className="text-[13px] text-cc-soft mt-1 leading-normal">
          Each tick analyses the last 16 s, a much shorter piece than the whole videos uploads are judged on. On validation
          windows, two thirds of normal scenes were never flagged, but some normal scenes were flagged almost every tick.{" "}
          <Link to="/about" className="text-cc-accent">About</Link>
        </div>
      </div>

      <Tabs tab={tab} onTab={switchTab} disabled={feed.running} />

      <section id="live-panel" role="tabpanel" aria-label={tab === "webcam" ? "Webcam" : "Simulated CCTV feed"} className={`${PANEL} p-5 flex flex-col gap-4`}>
        <div className="flex flex-wrap gap-4 items-end">
          <label className="flex flex-col gap-1 text-[13px] text-cc-soft">
            Camera name
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              disabled={feed.running}
              maxLength={40}
              aria-invalid={!nameOk}
              className="min-h-[40px] w-[180px] px-3 rounded-lg border border-cc-line bg-cc-bg text-cc-hi font-mono"
            />
          </label>
          <label className="flex flex-col gap-1 text-[13px] text-cc-soft">
            Minimum interval
            <select
              value={intervalMs}
              onChange={(e) => setIntervalMs(Number(e.target.value))}
              className="min-h-[40px] px-3 rounded-lg border border-cc-line bg-cc-bg text-cc-hi"
            >
              {INTERVALS.map((i) => (
                <option key={i.ms} value={i.ms}>{i.label}</option>
              ))}
            </select>
          </label>
          {tab === "sim" && (
            <label className="flex flex-col gap-1 text-[13px] text-cc-soft">
              Test video (UCF-Crime Anomaly_Test)
              <select
                value={simId}
                onChange={(e) => setSimId(e.target.value)}
                disabled={feed.running || !sims.data}
                className="min-h-[40px] max-w-[340px] px-3 rounded-lg border border-cc-line bg-cc-bg text-cc-hi"
                data-testid="sim-select"
              >
                {!sims.data && <option value="">{sims.isError ? "Could not load the list" : "Loading…"}</option>}
                {Object.entries(
                  (sims.data ?? []).reduce<Record<string, SimVideo[]>>((g, v) => ((g[v.class] ??= []).push(v), g), {}),
                ).map(([cls, vs]) => (
                  <optgroup key={cls} label={cls}>
                    {vs.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}{v.duration_s != null ? ` · ${Math.round(v.duration_s)} s` : ""}
                      </option>
                    ))}
                  </optgroup>
                ))}
              </select>
            </label>
          )}
          {feed.running ? (
            <button className={OUTLINE_BTN} onClick={stopAll}>Stop</button>
          ) : (
            <button
              className="min-h-[44px] px-6 rounded-lg border-0 bg-cc-button text-white font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
              onClick={start}
              disabled={!canStart}
            >
              {tab === "webcam" ? "Start camera" : "Start feed"}
            </button>
          )}
        </div>
        {!nameOk && <div className="text-[13px] text-cc-red">Camera name: 1–40 letters, digits, space, _ . - (starting with a letter or digit).</div>}
        {status && !status.live && <div className="text-[13px] text-cc-red">Live analysis is not available on this server.</div>}
        {camError && <div className="text-[13px] text-cc-red" role="alert">Could not start: {camError}</div>}
        <div className="text-[13px] text-cc-dim leading-normal">
          {tab === "webcam"
            ? "The camera starts only when you press Start (the browser asks for permission). "
            : "Plays a stored test video as if it were a camera; its incidents and alerts are marked SIMULATED. "}
          Frames stay in this page's memory (the last 16 s). Only a flagged tick stores its 16-s clip and a snapshot on the
          server.
        </div>

        <div className="flex flex-wrap gap-5">
          <div className="flex-[3_1_420px] min-w-0">
            <div
              className={`relative aspect-[4/3] bg-cc-frame rounded-[10px] overflow-hidden ${flagged ? "animate-pulse" : ""}`}
              style={{ border: `3px solid ${flagged ? SEVERITY_COLOR.CRITICAL : "var(--cc-line)"}` }}
              data-testid="live-tile"
              data-flagged={flagged}
            >
              <video
                ref={video}
                muted
                playsInline
                crossOrigin="anonymous"
                onEnded={() => tab === "sim" && feed.running && void feed.finish()}
                className="absolute inset-0 w-full h-full object-contain"
                aria-label={tab === "webcam" ? "Webcam preview" : "Simulated CCTV feed"}
              />
              {!feed.running && !last && (
                <div className="absolute inset-0 flex items-center justify-center text-[13px] text-[#8FA0B0]">
                  {tab === "webcam" ? "Camera off" : "Feed stopped"}
                </div>
              )}
              <div className={`${overlay} top-2.5 left-2.5`}>{name || "—"}</div>
              <div className={`${overlay} top-2.5 right-2.5`} data-testid="rec">
                {feed.running ? <span className="text-cc-red font-bold">● REC</span> : "○ NOT RECORDING"}
              </div>
              {tab === "sim" && <div className={`${overlay} bottom-2.5 left-2.5 text-[#F5B341]`}>SIMULATED FEED</div>}
              {flagged && (
                <div className="absolute bottom-2.5 right-2.5 font-mono text-xs font-bold px-2 py-[3px] rounded" style={{ background: SEVERITY_COLOR.CRITICAL, color: "var(--cc-badgeink)" }}>
                  CRITICAL
                </div>
              )}
              {feed.inFlight && <div className={`${overlay} bottom-2.5 left-1/2 -translate-x-1/2`}>ANALYSING…</div>}
            </div>
            {tab === "sim" && sim && (
              <div className="text-[13px] text-cc-amber mt-2" data-testid="sim-truth">Ground truth (test set): {sim.class}</div>
            )}
          </div>

          <div className="flex-[2_1_280px] min-w-0 flex flex-col gap-3" aria-live="polite">
            <div className={`rounded-[10px] px-4 py-3.5 border ${flagged ? "bg-cc-alarm border-cc-dangerline" : "bg-cc-bg border-cc-line"}`} data-testid="readout">
              {last ? (
                <>
                  <div className={`text-[13px] font-semibold ${flagged ? "text-cc-dangertext" : "text-cc-dim"}`}>
                    {flagged ? "Flagged: suspicious activity" : "Not flagged"}
                  </div>
                  <div className="text-[28px] font-bold text-cc-hi font-mono leading-tight">p = {last.p_anomalous.toFixed(2)}</div>
                  <div className="text-[13px] text-cc-soft mt-1">{thresholdText(status, last)}</div>
                  {last.incident === "created" && last.incident_id != null && (
                    <div className="mt-2">
                      <Link to={`/incidents/${last.incident_id}`} className="text-cc-accent font-semibold">
                        Incident {srcId(last.incident_id)} created
                      </Link>
                    </div>
                  )}
                  {last.incident === "cooldown" && (
                    <div className="mt-2 text-[13px] text-cc-soft">
                      Still flagged: within the {status?.live?.cooldown_s ?? 60}-s cooldown, so no new incident or alert.
                    </div>
                  )}
                </>
              ) : (
                <>
                  <div className="text-[13px] text-cc-dim">No result yet</div>
                  <div className="text-[13px] text-cc-soft mt-1">
                    {feed.running ? `Filling the 16-s window: ${feed.bufferSpanS.toFixed(1)} s` : thresholdText(status, null)}
                  </div>
                </>
              )}
            </div>
            {last?.top3?.length ? (
              <div>
                <div className="text-[13px] font-semibold text-cc-hi mb-1.5">Possible classes (not confirmed)</div>
                {last.top3.map((c) => (
                  <div key={c.class} className="flex justify-between text-[13px] text-cc-soft">
                    <span>{c.class}</span>
                    <span className="font-mono">{pct(c.p)}</span>
                  </div>
                ))}
              </div>
            ) : null}
            {feed.running && feed.hidden && (
              <div className="rounded-[6px] border border-cc-red px-3 py-2 text-[13px] font-semibold text-cc-red" role="alert" data-testid="live-hidden">
                {HIDDEN_TEXT}. The browser slows a hidden tab, so capture and ticks stop until this tab is shown again;
                then a fresh 16-s window is collected.
              </div>
            )}
            {feed.running && !feed.hidden && feed.lowFps && (
              <div className="text-[13px] text-cc-amber" role="status" data-testid="live-lowfps">{feed.lowFps}</div>
            )}
            {(feed.paused || feed.notice) && (
              <div className="text-[13px] text-cc-amber" role="status" data-testid="live-notice">{feed.paused ?? feed.notice}</div>
            )}
            {feed.ended && <div className="text-[13px] text-cc-soft">The test video ended; the feed stopped.</div>}
            <div className="text-[13px] text-cc-dim">
              {feed.running
                ? `Buffer ${feed.bufferFrames} frames · ${feed.bufferSpanS.toFixed(1)} s · ${Math.round(feed.bufferKB)} KB` +
                  (feed.inFlight ? " · analysing" : feed.nextTickInS != null ? ` · next tick in ${Math.ceil(feed.nextTickInS)} s` : "")
                : `${feed.ticks.length} tick${feed.ticks.length === 1 ? "" : "s"} this session`}
            </div>
          </div>
        </div>
      </section>

      <div className="flex flex-wrap gap-5">
        <section aria-labelledby="pchart-h" className={`${PANEL} p-5 flex-[3_1_420px] min-w-0`}>
          <h2 id="pchart-h" className={`${SECTION_TITLE} mb-3`}>p per tick (last {HISTORY})</h2>
          <PChart ticks={feed.ticks} threshold={thr} />
          <div className="text-[12px] text-cc-dim mt-2">Dashed line: threshold {fmtThreshold(thr)}. Red dots: flagged ticks.</div>
        </section>
        <section aria-labelledby="lat-h" className={`${PANEL} p-5 flex-[2_1_280px] min-w-0`} data-testid="latency">
          <h2 id="lat-h" className={`${SECTION_TITLE} mb-3`}>Latency (measured here)</h2>
          <dl className="m-0 grid grid-cols-[minmax(0,1fr)_auto_auto] gap-x-4 gap-y-1.5 text-[13px]">
            <dt className="text-cc-dim" />
            <dd className="m-0 text-cc-dim">last</dd>
            <dd className="m-0 text-cc-dim">median</dd>
            <dt className="text-cc-soft">Newest frame → result</dt>
            <dd className="m-0 font-mono text-cc-hi">{secs(lastTick?.captureToResultS)}</dd>
            <dd className="m-0 font-mono text-cc-hi">{secs(median(cap))}</dd>
            <dt className="text-cc-soft">Server analysis</dt>
            <dd className="m-0 font-mono text-cc-hi">{secs(lastTick?.serverS)}</dd>
            <dd className="m-0 font-mono text-cc-hi">{secs(median(srv))}</dd>
            <dt className="text-cc-soft">Frames per tick</dt>
            <dd className="m-0 font-mono text-cc-hi" data-testid="frames-last">{framesText(lastTick)}</dd>
            <dd className="m-0 font-mono text-cc-hi">{fr.length ? median(fr) : "—"}</dd>
          </dl>
          <div className="text-[12px] text-cc-dim mt-2">
            Full rate is about 128 frames per 16-s window (8 fps); a tick needs at least {MIN_TICK_FRAMES}.
          </div>
          {last?.timing_s && (
            <div className="text-[12px] text-cc-dim mt-2">
              Last tick on the server: decode {last.timing_s.decode.toFixed(2)} s · features {last.timing_s.features.toFixed(2)} s · head{" "}
              {last.timing_s.head.toFixed(2)} s
            </div>
          )}
          <div className="text-[12px] text-cc-dim mt-2">
            {feed.ticks.length} tick{feed.ticks.length === 1 ? "" : "s"} this session. Worst case from an event to a flag: about one
            interval plus one analysis.
          </div>
        </section>
      </div>
    </div>
  );
}
