import { useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { apiUrl, consoleApi } from "@/api/consoleApi";
import { useIncident, useSystemStatus } from "@/hooks/useConsole";
import { MODE_LABEL, SEVERITY_COLOR, fmtThreshold, formatClock, formatLocal, pct, thresholdFor } from "@/lib/console";
import {
  GROUP_MEMBERS,
  answerConfidence,
  answerLabel,
  flagProbability,
  peakOf,
  srcId,
  timelineClock,
  timelineLabels,
  videoPlayable,
} from "@/lib/incident";
import type { Incident, TimelineSegment } from "@/types/console";
import { SeverityTag } from "./MonitoringWall";

const overlay = "font-mono absolute text-xs text-cc-hi bg-[rgba(4,7,10,0.72)] px-2 py-[3px] rounded-[3px] pointer-events-none";
const outlineBtn =
  "min-h-[44px] px-3.5 rounded-md border bg-transparent focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent";

// ------------------------------------------------------------------------------------------ export
/** The JSON a user downloads: the incident as served, plus when and from where it was exported. */
export function exportPayload(inc: Incident, now = new Date()) {
  return { exported_at: now.toISOString(), source: "VioDetect v3 console", incident_id: srcId(inc.id), ...inc };
}

function downloadJson(inc: Incident) {
  const blob = new Blob([JSON.stringify(exportPayload(inc), null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `incident-${srcId(inc.id)}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ------------------------------------------------------------------------------------------ timeline
/** Bar colour by score relative to this video's peak (the score is relative, not a probability). */
function barColor(score: number, max: number) {
  const r = max > 0 ? score / max : 0;
  return r >= 0.9 ? "#F0524D" : r >= 0.5 ? "#F5B341" : "#2B5A78";
}

function Timeline({ segments, duration, onSeek }: {
  segments: TimelineSegment[];
  duration: number | null;
  onSeek: ((t: number) => void) | null;
}) {
  const peak = peakOf(segments)!;
  const max = peak.score;
  const clock = timelineClock(segments, duration);
  const labels = timelineLabels(segments, duration);
  const cols = { gridTemplateColumns: `repeat(${segments.length}, minmax(0, 1fr))` };
  return (
    <div className="px-3.5 pt-3 pb-4 break-inside-avoid">
      <div className="flex justify-between flex-wrap gap-1.5 text-xs text-cc-dim mb-2">
        <span>
          Anomaly timeline: relative score per segment, not a probability.
          {onSeek ? " Click a bar to jump there." : ""}
        </span>
        <span className="font-mono text-cc-red">
          PEAK {clock(peak.t_start)}–{clock(peak.t_end)}
        </span>
      </div>
      <div className="grid gap-1 items-end h-24 border-b border-cc-line2" style={cols} data-testid="timeline">
        {segments.map((s) => (
          <button
            key={s.segment}
            type="button"
            onClick={() => onSeek?.(s.t_start)}
            disabled={!onSeek}
            aria-label={`Segment ${clock(s.t_start)} to ${clock(s.t_end)}, score ${s.score.toFixed(2)}${s === peak ? ", peak" : ""}`}
            className="h-full flex items-end p-0 border-0 bg-transparent cursor-pointer disabled:cursor-default focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
          >
            <span
              className="block w-full"
              style={{
                height: `${Math.max(3, (s.score / (max || 1)) * 100)}%`,
                background: barColor(s.score, max),
                outline: s === peak ? "2px solid #FFFFFF" : undefined,
                outlineOffset: 1,
              }}
            />
          </button>
        ))}
      </div>
      <div className="font-mono grid gap-1 text-[10px] text-cc-dim mt-1 whitespace-nowrap" style={cols} aria-hidden="true" data-testid="timeline-labels">
        {segments.map((s, i) => (
          <span key={s.segment} className={s === peak ? "text-cc-hi" : ""}>
            {labels[i]}
          </span>
        ))}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------------------------------ player
export const UNPLAYABLE_TEXT = "This video format can't play in the browser — snapshot and timeline only";

function Footage({ inc }: { inc: Incident }) {
  const video = useRef<HTMLVideoElement>(null);
  const [t, setT] = useState(0);
  const [dur, setDur] = useState<number | null>(inc.duration_s);
  // null until the browser has tried the file; false = a codec it can't show (8.5 item 6)
  const [playable, setPlayable] = useState<boolean | null>(null);
  const peak = peakOf(inc.timeline);
  const color = SEVERITY_COLOR[inc.severity];
  const snap = inc.snapshot_url ? apiUrl(inc.snapshot_url) : null;
  const canPlay = !!inc.video_url && playable !== false;

  const seek = (s: number) => {
    if (video.current) {
      video.current.currentTime = s;
      setT(s);
    }
  };

  return (
    <section aria-label="Footage" className="flex-[3_1_560px] min-w-0 bg-cc-panel border border-cc-line rounded-lg overflow-hidden">
      {/* Full panel width, fixed height; the video is centred inside it (object-contain). The overlays sit at
          the top so they never cover the native control bar at the bottom (8.5 items 1 and 2). */}
      <div
        className="relative w-full h-[clamp(240px,52vh,460px)] bg-cc-well flex items-center justify-center print:hidden"
        style={{ borderBottom: `2px solid ${color}` }}
        data-testid="player-box"
      >
        {canPlay ? (
          <video
            ref={video}
            src={apiUrl(inc.video_url!)}
            controls
            preload="metadata"
            className="block w-full h-full object-contain"
            onTimeUpdate={(e) => setT(e.currentTarget.currentTime)}
            onError={() => setPlayable(false)}
            onLoadedMetadata={(e) => {
              const v = e.currentTarget;
              if (Number.isFinite(v.duration)) setDur(v.duration);
              setPlayable(videoPlayable({ type: "loadedmetadata", videoWidth: v.videoWidth }));
            }}
            aria-label={`Stored video ${inc.filename}`}
          />
        ) : inc.video_url ? (
          <div className="w-full h-full flex flex-col items-center justify-center gap-3 p-4" data-testid="unplayable">
            {snap && <img src={snap} alt={`Peak frame of ${srcId(inc.id)} (video can't play)`} className="max-h-[70%] max-w-full object-contain rounded" />}
            <p role="status" className="m-0 text-center text-sm text-cc-amber">
              {UNPLAYABLE_TEXT}
            </p>
          </div>
        ) : (
          <div className="text-cc-faint text-center text-xs leading-relaxed px-4">
            {inc.legacy ? "No stored video: legacy CNN record." : "No stored video for this incident."}
          </div>
        )}
        <div className={`${overlay} top-2.5 left-3 max-w-[60%] truncate`}>
          {srcId(inc.id)} · {inc.filename}
        </div>
        <div className={`${overlay} top-[36px] left-3 text-cc-soft`} data-testid="analysed-overlay">
          ANALYSED {formatLocal(inc.timestamp_utc)} · {inc.mode ? MODE_LABEL[inc.mode] : "LEGACY"}
        </div>
        {canPlay && (
          <div className={`${overlay} top-2.5 right-3`} data-testid="playback">
            ▶ PLAYBACK {formatClock(t)} / {formatClock(dur)}
          </div>
        )}
      </div>
      {/* Print: the peak snapshot instead of a black video box (8.5 item 3). */}
      <div className="hidden print:block px-3.5 pt-3 break-inside-avoid" data-testid="print-snapshot">
        {snap ? (
          <figure className="m-0">
            <img src={snap} alt={`Peak frame of ${srcId(inc.id)} (print)`} className="block max-h-[85mm] max-w-full object-contain mx-auto" />
            <figcaption className="text-[11px] mt-1 text-center">
              Peak frame{peak ? ` · ${timelineClock(inc.timeline ?? [], inc.duration_s)(inc.details?.snapshot?.t ?? peak.t_start)}` : ""}
            </figcaption>
          </figure>
        ) : (
          <p className="m-0 text-xs">No snapshot stored for this incident.</p>
        )}
      </div>
      {canPlay && peak && (
        <div className="px-3.5 pt-3 print:hidden">
          <button
            type="button"
            onClick={() => seek(peak.t_start)}
            className={`${outlineBtn} border-[#2F4A60] text-[#B5E1FA]`}
          >
            Jump to peak ({formatClock(peak.t_start)})
          </button>
        </div>
      )}
      {inc.timeline?.length ? (
        <Timeline segments={inc.timeline} duration={dur ?? inc.duration_s} onSeek={canPlay ? seek : null} />
      ) : null}
    </section>
  );
}

// ------------------------------------------------------------------------------------------ report
function tierHeading(inc: Incident): string {
  if (inc.legacy) return "LEGACY CNN RESULT";
  if (inc.mode === "fast") return "FAST MODE · FLAG ONLY, NO CLASS CLAIM";
  return { class: "ANSWER · CLASS (CALIBRATED)", group: "ANSWER · GROUP (CALIBRATED)", uncertain: "ANSWER · UNCERTAIN" }[
    inc.decision_tier as "class" | "group" | "uncertain"
  ] ?? "ANSWER";
}

function Report({ inc }: { inc: Incident }) {
  const { data: status } = useSystemStatus();
  const flag = flagProbability(inc);
  const thr = flag?.threshold ?? (inc.mode ? thresholdFor(status, inc.mode) : undefined);
  const conf = answerConfidence(inc);
  const critical = inc.severity === "CRITICAL";
  const peak = peakOf(inc.timeline);
  const snapT = inc.details?.snapshot?.t ?? peak?.t_start ?? null;
  const v = inc.details?.video;
  const top3Title = inc.mode === "fast" ? "Possible classes (not confirmed)" : "Top-3";

  return (
    <article aria-label="Report" className="flex-[2_1_320px] min-w-0 flex flex-col gap-3">
      <div
        className="rounded-lg p-3.5 border"
        style={critical ? { background: "#1F0E10", borderColor: "#5A2427" } : { background: "#0C1218", borderColor: "#1E2A36" }}
      >
        <div className="font-mono text-[11px] tracking-[0.08em]" style={{ color: critical ? "#F79B97" : "#8FA0B0" }}>
          {tierHeading(inc)}
        </div>
        <div className="text-[22px] font-bold text-white mt-0.5" data-testid="answer">
          {answerLabel(inc)}{" "}
          {conf != null && (
            <span className="font-mono text-lg" style={{ color: critical ? "#F79B97" : "#8FA0B0" }}>
              {pct(conf)}
            </span>
          )}
        </div>
        {inc.decision_tier === "group" && inc.group_label && GROUP_MEMBERS[inc.group_label] && (
          <div className="text-xs text-cc-soft mt-1">Group members: {GROUP_MEMBERS[inc.group_label].join(", ")}</div>
        )}
        {!inc.legacy && (
          <div className="text-xs text-cc-text mt-1" data-testid="flag-line">
            {flag ? (
              <>
                Flagged violent / crime: <span className="font-mono">p = {flag.p.toFixed(2)}</span> (threshold{" "}
                {fmtThreshold(thr)}){flag.p >= (thr ?? Infinity) ? "" : " · not flagged"}
              </>
            ) : (
              <>Violent / crime flag p: not recorded (analysed before 8.3). Threshold {fmtThreshold(thr)}.</>
            )}
          </div>
        )}
        {inc.ground_truth && (
          <div className="text-xs text-cc-amber mt-2" data-testid="ground-truth">
            Ground truth (test set): {inc.ground_truth.class}
          </div>
        )}
      </div>

      {inc.top3?.length ? (
        <section aria-labelledby="top3-h" className="bg-cc-panel border border-cc-line rounded-lg p-3.5">
          <h2 id="top3-h" className="m-0 mb-2 text-xs font-normal text-cc-dim">
            {top3Title}
          </h2>
          {inc.top3.map((c, i) => (
            <div key={c.class} className="grid grid-cols-[110px_1fr_44px] gap-2 items-center mb-1.5 last:mb-0">
              <span>{c.class}</span>
              <span className="h-2 bg-[#16222D] rounded" aria-hidden="true">
                <span
                  className="block h-2 rounded"
                  style={{ width: `${Math.round(c.p * 100)}%`, background: i === 0 ? "#7CC8F2" : "#4E7C99" }}
                />
              </span>
              <span className="font-mono text-right">{pct(c.p)}</span>
            </div>
          ))}
        </section>
      ) : null}

      <section aria-label="Snapshot and facts" className="bg-cc-panel border border-cc-line rounded-lg p-3.5 flex flex-wrap gap-3.5">
        <div className="flex-[0_0_160px] print:hidden">
          {inc.snapshot_url ? (
            <img
              src={apiUrl(inc.snapshot_url)}
              alt={`Peak frame of ${srcId(inc.id)}`}
              className="w-40 rounded border border-cc-line2 block"
            />
          ) : (
            <div className="w-40 h-[120px] bg-cc-well border border-cc-line2 rounded flex items-center justify-center text-[11px] text-cc-faint">
              no snapshot
            </div>
          )}
          {inc.snapshot_url && snapT != null && (
            <div className="font-mono text-[11px] text-cc-dim mt-1">peak frame · {formatClock(snapT)}</div>
          )}
        </div>
        <dl className="font-mono m-0 text-[11px] text-cc-dim grid grid-cols-[auto_1fr] gap-x-2.5 gap-y-1 content-start">
          <dt>MODE</dt>
          <dd className="m-0 text-cc-hi">
            {inc.mode ? `${inc.mode}${inc.timeline ? ` · ${inc.timeline.length} segments` : ""}` : "legacy CNN"}
          </dd>
          {inc.duration_s != null && (
            <>
              <dt>VIDEO</dt>
              <dd className="m-0 text-cc-hi">
                {formatClock(inc.duration_s)}
                {v?.fps ? ` · ${Math.round(v.fps)} fps` : ""}
              </dd>
            </>
          )}
          {inc.processing_s != null && (
            <>
              <dt>PROCESSING</dt>
              <dd className="m-0 text-cc-hi">
                {inc.processing_s.toFixed(1)} s{inc.details?.model_loaded_in_job ? " (incl. model load)" : ""}
              </dd>
            </>
          )}
          {inc.model_version && (
            <>
              <dt>MODEL</dt>
              <dd className="m-0 text-cc-hi break-all">{inc.model_version}</dd>
            </>
          )}
          <dt>ANALYSED</dt>
          <dd className="m-0 text-cc-hi">{formatLocal(inc.timestamp_utc, { seconds: true })}</dd>
        </dl>
      </section>
    </article>
  );
}

// ------------------------------------------------------------------------------------------ page
function DeleteIncident({ inc }: { inc: Incident }) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();
  const qc = useQueryClient();
  const what = [inc.video_url && "the stored video", inc.snapshot_url && "its snapshot"].filter(Boolean).join(" and ");

  const confirm = async (e: React.MouseEvent) => {
    e.preventDefault(); // keep the dialog open until the server answers
    setBusy(true);
    setError(null);
    try {
      const r = await consoleApi.deleteIncident(inc.id);
      await qc.invalidateQueries({ queryKey: ["incidents"] });
      qc.removeQueries({ queryKey: ["incident", inc.id] });
      setOpen(false);
      toast.success(
        `${srcId(inc.id)} deleted (${r.deleted_files.videos} video, ${r.deleted_files.snapshots} snapshot removed).`,
      );
      navigate("/");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <AlertDialog open={open} onOpenChange={(o) => !busy && setOpen(o)}>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className={`${outlineBtn} border-[#5A2427] text-[#F79B97]`}
      >
        Delete incident
      </button>
      <AlertDialogContent className="console bg-cc-panel border-cc-line2 text-cc-text">
        <AlertDialogHeader>
          <AlertDialogTitle className="text-cc-hi">Delete {srcId(inc.id)}?</AlertDialogTitle>
          <AlertDialogDescription className="text-cc-soft">
            This permanently deletes the record of {inc.filename}
            {what ? <>, and {what} stored on D:</> : null}. It cannot be undone.
          </AlertDialogDescription>
        </AlertDialogHeader>
        {error && (
          <p role="alert" className="m-0 text-cc-red text-sm">
            {error}
          </p>
        )}
        <AlertDialogFooter>
          <AlertDialogCancel disabled={busy} className="bg-transparent border-cc-line2 text-cc-soft hover:bg-cc-active hover:text-cc-hi">
            Cancel
          </AlertDialogCancel>
          <AlertDialogAction onClick={confirm} disabled={busy} className="bg-[#B23A36] text-white hover:bg-[#C9443F]">
            {busy ? "Deleting…" : "Delete permanently"}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

export function IncidentDetail() {
  const { id } = useParams();
  const num = Number(id);
  const valid = Number.isInteger(num) && num > 0;
  const { data: inc, isLoading, isError } = useIncident(valid ? num : undefined);

  return (
    <>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2.5">
        <Link to="/log" className="text-xs text-cc-accent print:hidden">
          ← Incident Log
        </Link>
        <h1 className="m-0 text-lg font-semibold text-cc-hi">
          Incident {valid ? srcId(num) : id}
          {inc ? ` · ${inc.filename}` : ""}
        </h1>
        {inc && <SeverityTag severity={inc.severity} />}
        {inc?.legacy && <span className="font-mono text-[11px] text-cc-dim border border-cc-line2 px-1.5 rounded-[3px]">LEGACY</span>}
        {inc && (
          <span className="ml-auto flex flex-wrap gap-2 print:hidden">
            <button type="button" onClick={() => window.print()} className={`${outlineBtn} border-[#2F4A60] text-[#B5E1FA]`}>
              Print
            </button>
            <button type="button" onClick={() => downloadJson(inc)} className={`${outlineBtn} border-[#2F4A60] text-[#B5E1FA]`}>
              Export JSON
            </button>
            <DeleteIncident inc={inc} />
          </span>
        )}
      </div>
      {!valid && <p role="alert" className="m-0 text-cc-red">Not a valid incident id.</p>}
      {isLoading && <p role="status" className="m-0 text-cc-dim">Loading…</p>}
      {isError && (
        <p role="alert" className="m-0 text-cc-red">
          Incident not found. It may have been deleted. <Link to="/log" className="text-cc-accent">Open the Incident Log</Link>.
        </p>
      )}
      {inc && (
        <div className="flex flex-wrap gap-3.5">
          <Footage key={inc.id} inc={inc} />
          <Report inc={inc} />
        </div>
      )}
    </>
  );
}
