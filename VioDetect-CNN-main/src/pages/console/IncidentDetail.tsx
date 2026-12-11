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
import { MODE_LABEL, SEVERITY_COLOR, fmtThreshold, formatClock, formatLocal, pct, thresholdFor, zoneName } from "@/lib/console";
import { OUTLINE_BTN, PANEL, SECTION_TITLE } from "@/components/console/ConsoleLayout";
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

// The player and snapshots keep a dark frame in both themes (8.6), so text on them uses fixed light colours.
const overlay = "font-mono absolute text-xs text-[#EEF3F7] bg-[rgba(4,7,10,0.78)] px-2 py-1 rounded pointer-events-none";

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
/**
 * Bar colour by score relative to this video's peak (the score is relative, not a probability).
 * 8.6: red / amber only when the video is flagged; a video that is not flagged gets neutral blue-grey bars.
 */
export function timelineBarColor(score: number, max: number, flagged: boolean): string {
  const r = max > 0 ? score / max : 0;
  if (!flagged) return r >= 0.9 ? "var(--cc-neutral)" : "var(--cc-barlow)";
  return r >= 0.9 ? "var(--cc-red)" : r >= 0.5 ? "var(--cc-amber)" : "var(--cc-barlow)";
}

function Timeline({ segments, duration, flagged, onSeek }: {
  segments: TimelineSegment[];
  duration: number | null;
  flagged: boolean;
  onSeek: ((t: number) => void) | null;
}) {
  const peak = peakOf(segments)!;
  const max = peak.score;
  const clock = timelineClock(segments, duration);
  const labels = timelineLabels(segments, duration);
  const cols = { gridTemplateColumns: `repeat(${segments.length}, minmax(0, 1fr))` };
  const range = `${clock(peak.t_start)}–${clock(peak.t_end)}`;
  return (
    <div className="px-5 pt-4 pb-5 flex flex-col gap-2.5 break-inside-avoid">
      <div className="flex justify-between items-center flex-wrap gap-2">
        <h2 className={SECTION_TITLE}>Anomaly timeline</h2>
        {onSeek && (
          <button type="button" onClick={() => onSeek(peak.t_start)} className={`${OUTLINE_BTN} min-h-[40px] print:hidden`}>
            Jump to peak ({clock(peak.t_start)})
          </button>
        )}
      </div>
      <div className="grid gap-1.5 items-end h-[110px] border-b border-cc-line2" style={cols} data-testid="timeline">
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
              className="block w-full rounded-t-[3px]"
              data-testid="timeline-bar"
              style={{
                height: `${Math.max(3, (s.score / (max || 1)) * 100)}%`,
                background: timelineBarColor(s.score, max, flagged),
                outline: s === peak ? "2px solid var(--cc-ring)" : undefined,
                outlineOffset: 1,
              }}
            />
          </button>
        ))}
      </div>
      <div className="font-mono grid gap-1.5 text-xs text-cc-dim whitespace-nowrap" style={cols} aria-hidden="true" data-testid="timeline-labels">
        {segments.map((s, i) => (
          <span key={s.segment} className={s === peak ? "text-cc-hi" : ""}>
            {labels[i]}
          </span>
        ))}
      </div>
      <div className="flex justify-between flex-wrap gap-2 text-[13px] text-cc-dim">
        <span>
          Relative score per segment, not a probability.
          {onSeek ? " Click a bar to jump there." : ""}
        </span>
        {flagged ? (
          <span className="font-mono text-cc-red" data-testid="peak-label">PEAK {range}</span>
        ) : (
          <span className="font-mono text-cc-soft" data-testid="peak-label">
            Highest segment (video not flagged) {range}
          </span>
        )}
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
    <section aria-label="Footage" className={`${PANEL} flex-[3_1_520px] min-w-0 overflow-hidden`}>
      {/* Full panel width, fixed height; the video is centred inside it (object-contain). The overlays sit at
          the top so they never cover the native control bar at the bottom (8.5 items 1 and 2). */}
      <div
        className="relative w-full h-[clamp(260px,52vh,440px)] bg-cc-frame flex items-center justify-center print:hidden"
        style={{ borderBottom: `3px solid ${color}` }}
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
            <p role="status" className="m-0 text-center text-sm text-[#F5B341]">
              {UNPLAYABLE_TEXT}
            </p>
          </div>
        ) : (
          <div className="text-[#8FA0B0] text-center text-[13px] leading-relaxed px-4">
            {inc.legacy ? "No stored video: legacy CNN record." : "No stored video for this incident."}
          </div>
        )}
        <div className={`${overlay} top-3 left-3`} data-testid="analysed-overlay">
          ANALYSED {formatLocal(inc.timestamp_utc)} · {inc.mode ? MODE_LABEL[inc.mode] : "LEGACY"}
        </div>
        {canPlay && (
          <div className={`${overlay} top-3 right-3`} data-testid="playback">
            ▶ PLAYBACK {formatClock(t)} / {formatClock(dur)}
          </div>
        )}
      </div>
      {/* Print: the peak snapshot instead of a black video box (8.5 item 3). */}
      <div className="hidden print:block px-5 pt-4 break-inside-avoid" data-testid="print-snapshot">
        {snap ? (
          <figure className="m-0">
            <img src={snap} alt={`Peak frame of ${srcId(inc.id)} (print)`} className="block max-h-[85mm] max-w-full object-contain mx-auto" />
            <figcaption className="text-xs mt-1 text-center">
              Peak frame{peak ? ` · ${timelineClock(inc.timeline ?? [], inc.duration_s)(inc.details?.snapshot?.t ?? peak.t_start)}` : ""}
            </figcaption>
          </figure>
        ) : (
          <p className="m-0 text-xs">No snapshot stored for this incident.</p>
        )}
      </div>
      {inc.timeline?.length ? (
        <Timeline
          segments={inc.timeline}
          duration={dur ?? inc.duration_s}
          flagged={inc.severity === "CRITICAL"}
          onSeek={canPlay ? seek : null}
        />
      ) : null}
    </section>
  );
}

// ------------------------------------------------------------------------------------------ report
function tierHeading(inc: Incident): string {
  if (inc.legacy) return "Legacy CNN result";
  if (inc.mode === "fast") return "Fast mode · flag only, no class claim";
  return { class: "Answer · class (calibrated)", group: "Answer · group (calibrated)", uncertain: "Answer · uncertain" }[
    inc.decision_tier as "class" | "group" | "uncertain"
  ] ?? "Answer";
}

/** Facts beside the snapshot, in groups (8.6). Pure: unit-tested. */
export function factGroups(inc: Incident): { title: string; rows: { k: string; v: string }[] }[] {
  const v = inc.details?.video;
  const analysis = [
    { k: "Mode", v: inc.mode ? `${inc.mode}${inc.timeline ? ` · ${inc.timeline.length} segments` : ""}` : "legacy CNN" },
    ...(inc.model_version ? [{ k: "Model", v: inc.model_version }] : []),
    { k: "Analysed", v: `${formatLocal(inc.timestamp_utc, { seconds: true })} ${zoneName()}`.trim() },
  ];
  const out = [{ title: "Analysis", rows: analysis }];
  if (inc.duration_s != null)
    out.push({
      title: "Video",
      rows: [{ k: "Length", v: `${formatClock(inc.duration_s)}${v?.fps ? ` · ${Math.round(v.fps)} fps` : ""}${v?.frames ? ` · ${v.frames.toLocaleString("en-US")} frames` : ""}` }],
    });
  if (inc.processing_s != null)
    out.push({
      title: "Timing",
      rows: [{ k: "Processing", v: `${inc.processing_s.toFixed(1)} s${inc.details?.model_loaded_in_job ? " (incl. model load)" : ""}` }],
    });
  return out;
}

function Report({ inc }: { inc: Incident }) {
  const { data: status } = useSystemStatus();
  const flag = flagProbability(inc);
  const thr = flag?.threshold ?? (inc.mode ? thresholdFor(status, inc.mode) : undefined);
  const conf = answerConfidence(inc);
  const critical = inc.severity === "CRITICAL";
  const peak = peakOf(inc.timeline);
  const snapT = inc.details?.snapshot?.t ?? peak?.t_start ?? null;
  const top3Title = inc.mode === "fast" ? "Possible classes (not confirmed)" : "Top-3 classes";
  // 8.6: a fast run that is not flagged reads "Not flagged · p = 0.49 (threshold 0.71)"; the flag line would repeat it
  const fastNotFlagged = !inc.legacy && inc.mode === "fast" && inc.primary_prediction !== "Violent";
  const reached = flag != null && flag.p >= (thr ?? Infinity);

  return (
    <article aria-label="Report" className="flex-[2_1_420px] min-w-0 flex flex-col gap-4">
      <div
        className={`rounded-[10px] px-5 py-[18px] border ${critical ? "bg-cc-alarm border-cc-dangerline" : "bg-cc-panel border-cc-line"}`}
      >
        <div className={`text-[13px] font-semibold ${critical ? "text-cc-dangertext" : "text-cc-dim"}`}>{tierHeading(inc)}</div>
        <div className="text-[24px] leading-tight font-bold text-cc-hi mt-1" data-testid="answer">
          {answerLabel(inc)}
          {fastNotFlagged && thr != null ? ` (threshold ${fmtThreshold(thr)})` : ""}
          {conf != null && " "}
          {conf != null && (
            <span className={`font-mono text-lg ml-1 ${critical ? "text-cc-dangertext" : "text-cc-dim"}`}>{pct(conf)}</span>
          )}
        </div>
        {inc.decision_tier === "group" && inc.group_label && GROUP_MEMBERS[inc.group_label] && (
          <div className="text-[13px] text-cc-soft mt-1.5">Group members: {GROUP_MEMBERS[inc.group_label].join(", ")}</div>
        )}
        {!inc.legacy && !fastNotFlagged && (
          <div className="text-[14px] text-cc-text mt-2" data-testid="flag-line">
            {flag ? (
              reached ? (
                <>
                  Flagged violent / crime: <span className="font-mono">p = {flag.p.toFixed(2)}</span> (threshold {fmtThreshold(thr)})
                </>
              ) : (
                <>
                  Violent / crime flag: <span className="font-mono">p = {flag.p.toFixed(2)}</span> (threshold {fmtThreshold(thr)}) · not flagged
                </>
              )
            ) : (
              <>Violent / crime flag p: not recorded (analysed before 8.3). Threshold {fmtThreshold(thr)}.</>
            )}
          </div>
        )}
        {inc.details?.live && (
          <div className="text-[13px] text-cc-soft mt-2" data-testid="live-source">
            {inc.details.live.simulated
              ? `Simulated feed (a stored test video, not a real camera) · ${inc.details.live.source ?? ""}`
              : `Live camera · ${inc.details.live.source ?? ""}`}
            {" · 16-s window, live threshold"}
          </div>
        )}
        {inc.ground_truth && (
          <div className="text-[13px] text-cc-amber mt-2" data-testid="ground-truth">
            Ground truth (test set): {inc.ground_truth.class}
          </div>
        )}
      </div>

      {inc.top3?.length ? (
        <section aria-labelledby="top3-h" className={`${PANEL} px-5 py-[18px] break-inside-avoid`}>
          <h2 id="top3-h" className={`${SECTION_TITLE} mb-3`}>
            {top3Title}
          </h2>
          {inc.top3.map((c, i) => (
            <div key={c.class} className="grid grid-cols-[120px_minmax(0,1fr)_48px] gap-3 items-center mb-2.5 last:mb-0">
              <span className="text-cc-hi">{c.class}</span>
              <span className="h-2.5 bg-cc-track rounded-full" aria-hidden="true" data-testid="top3-track">
                <span
                  className="block h-2.5 rounded-full"
                  style={{ width: `${Math.round(c.p * 100)}%`, background: i === 0 ? "var(--cc-bartop)" : "var(--cc-barother)" }}
                />
              </span>
              <span className="font-mono text-right text-cc-hi">{pct(c.p)}</span>
            </div>
          ))}
        </section>
      ) : null}

      <section aria-labelledby="facts-h" className={`${PANEL} px-5 py-[18px] flex flex-col gap-4 break-inside-avoid`}>
        <h2 id="facts-h" className={SECTION_TITLE}>
          Facts
        </h2>
        <div className="grid grid-cols-1 sm:grid-cols-[172px_minmax(0,1fr)] gap-4">
          <figure className="m-0 print:hidden">
            {inc.snapshot_url ? (
              <img
                src={apiUrl(inc.snapshot_url)}
                alt={`Peak frame of ${srcId(inc.id)}`}
                className="w-[172px] rounded-md border border-cc-line2 block bg-cc-frame"
              />
            ) : (
              <div className="w-[172px] h-[129px] bg-cc-frame rounded-md flex items-center justify-center text-[13px] text-[#8FA0B0]">
                no snapshot
              </div>
            )}
            {inc.snapshot_url && snapT != null && (
              <figcaption className="text-[13px] text-cc-dim mt-1.5">
                Peak frame · {timelineClock(inc.timeline ?? [], inc.duration_s)(snapT)}
              </figcaption>
            )}
          </figure>
          <div className="flex flex-col gap-3" data-testid="facts">
            {factGroups(inc).map((g) => (
              <div key={g.title}>
                <h3 className="m-0 mb-1 text-xs font-semibold text-cc-dim">{g.title}</h3>
                <dl className="m-0 grid grid-cols-[96px_minmax(0,1fr)] gap-x-2 gap-y-0.5">
                  {g.rows.map((r) => (
                    <div key={r.k} className="contents">
                      <dt className="text-cc-soft">{r.k}</dt>
                      <dd className="m-0 text-cc-hi [overflow-wrap:anywhere]">{r.v}</dd>
                    </div>
                  ))}
                </dl>
              </div>
            ))}
          </div>
        </div>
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
        className={`${OUTLINE_BTN} border-cc-dangerline text-cc-dangertext`}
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
          <AlertDialogAction onClick={confirm} disabled={busy} className="bg-cc-red text-cc-badgeink hover:brightness-110">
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
      <div className="flex flex-wrap items-start gap-x-5 gap-y-3">
        <div className="flex flex-col gap-1 min-w-0">
          <Link to="/log" className="text-[13px] text-cc-accent print:hidden">
            ← Incident Log
          </Link>
          <div className="flex flex-wrap items-center gap-3">
            <h1 className="m-0 text-[22px] font-semibold text-cc-hi">Incident {valid ? srcId(num) : id}</h1>
            {inc && <SeverityTag severity={inc.severity} />}
            {inc?.legacy && <span className="font-mono text-xs text-cc-dim border border-cc-line2 px-1.5 rounded">LEGACY</span>}
          </div>
          {inc && (
            <div className="text-cc-soft [overflow-wrap:anywhere]" data-testid="incident-file">
              {inc.filename}
            </div>
          )}
        </div>
        {inc && (
          <span className="ml-auto flex flex-wrap gap-2.5 print:hidden">
            <button type="button" onClick={() => window.print()} className={OUTLINE_BTN}>
              Print
            </button>
            <button type="button" onClick={() => downloadJson(inc)} className={OUTLINE_BTN}>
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
        <div className="flex flex-wrap gap-5 items-start">
          <Footage key={inc.id} inc={inc} />
          <Report inc={inc} />
        </div>
      )}
    </>
  );
}
