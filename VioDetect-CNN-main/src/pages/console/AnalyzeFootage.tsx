import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { OUTLINE_BTN, PANEL, PageTitle } from "@/components/console/ConsoleLayout";
import { useAnalysisJob, useSystemStatus, useTiming } from "@/hooks/useConsole";
import { MODE_LABEL, MODE_NAME, accurateState, fmtThreshold, formatClock, modeTestSummary, pct, thresholdFor } from "@/lib/console";
import { parseLocal } from "@/lib/incident";
import type { JobSummary, Mode, SystemStatus, TimingStats } from "@/types/console";

// ------------------------------------------------------------------------------------------ helpers
const num = (s: number) => (s >= 100 ? `${Math.round(s)}` : s.toFixed(1));
const secs = (s: number | null | undefined) => (s == null ? "—" : `${num(s)} s`);
const secsRange = (a: number | null, b: number | null) =>
  a == null || b == null ? "—" : num(a) === num(b) ? secs(a) : `${num(a)}–${num(b)} s`;

/** Measured-time line of a mode card, from /api/v3/timing (all numbers computed by the backend). */
export function timingText(t: TimingStats | undefined, mode: Mode): string[] {
  if (!t) return [];
  const m = t[mode];
  const out: string[] = [];
  if (m.warm.n > 0) {
    const what = mode === "fast" ? "after the warm-up fix" : "with the model already loaded";
    out.push(`Typical time here: ${secs(m.warm.median_s)} (median of ${m.warm.n} run${m.warm.n > 1 ? "s" : ""} ${what})`);
  } else {
    out.push(mode === "fast" ? "No timed runs on record yet." : "No timed run with the model already loaded yet.");
  }
  if (m.cold.n > 0) {
    const range = secsRange(m.cold.min_s, m.cold.max_s);
    const why = mode === "fast" ? "before the warm-up fix" : "that also loaded the model";
    out.push(`Runs ${why}: ${range} (${m.cold.n}), not in the typical time.`);
  }
  if (m.unknown.n > 0) {
    out.push(`${m.unknown.n} earlier run${m.unknown.n > 1 ? "s" : ""} not counted: model loading was not recorded then.`);
  }
  return out;
}

const DESCRIPTION: Record<Mode, (thr: string) => string> = {
  fast: (thr) =>
    `Violent / not violent, and the top-3 possible classes. Flags when p ≥ ${thr} and alerts as "Suspicious activity".`,
  accurate: (thr) =>
    `A class when confident, else a group (Theft / Violence / Fire), else "Uncertain" with the top-3. Flagged violent when p ≥ ${thr}.`,
};

function ModeCard({ mode, checked, onPick, status, timing, disabled }: {
  mode: Mode;
  checked: boolean;
  onPick: (m: Mode) => void;
  status?: SystemStatus;
  timing?: TimingStats;
  disabled: boolean;
}) {
  const test = modeTestSummary(mode);
  const loadNote = mode === "accurate" && status ? accurateState(status.modes.accurate).note : null;
  return (
    <label
      className={`block px-5 py-4 rounded-[10px] border cursor-pointer has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-cc-accent ${
        checked ? "border-cc-selectedline bg-cc-selected" : "border-cc-line bg-cc-panel"
      } ${disabled ? "opacity-60 cursor-not-allowed" : ""}`}
      data-testid={`mode-${mode}`}
    >
      <span className="flex items-center gap-2">
        <input
          type="radio"
          name="mode"
          value={mode}
          checked={checked}
          disabled={disabled}
          onChange={() => onPick(mode)}
          className="accent-cc-accent"
        />
        <span className="font-semibold text-[16px] text-cc-hi">{MODE_NAME[mode]}</span>
        {mode === "fast" && <span className="text-xs font-semibold text-cc-modetag">default</span>}
      </span>
      <span className="block mt-2 text-cc-soft leading-normal">
        {DESCRIPTION[mode](fmtThreshold(thresholdFor(status, mode)))}
      </span>
      {/* counts and source: src/lib/console.ts MODE_TEST_RESULTS (docs/v3_phase7_backend.md 7.3) */}
      <span className="block mt-2 text-cc-soft leading-normal">
        Held-out test set: caught {pct(test.recall)} of crimes at {pct(test.falseAlarmRate)} false alarms.
      </span>
      <span className="block mt-2 text-[13px] text-cc-dim leading-normal" data-testid={`timing-${mode}`}>
        {timingText(timing, mode).map((line) => (
          <span key={line} className="block">
            {line}
          </span>
        ))}
        {loadNote && <span className="block text-cc-amber">{loadNote}</span>}
      </span>
    </label>
  );
}

// ------------------------------------------------------------------------------------------ progress
const STEPS = [
  { key: "queued", label: "Queued" },
  { key: "decode", label: "Reading video" },
  { key: "features", label: "Analysing frames" },
  { key: "head", label: "Deciding" },
] as const;

export function stepIndex(job: JobSummary): number {
  if (job.status === "done") return STEPS.length;
  if (job.status === "queued") return 0;
  const i = STEPS.findIndex((s) => s.key === job.stage);
  return i < 0 ? 1 : i;
}

function Elapsed({ since }: { since: number | null }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  return <>{since ? formatClock((now - since) / 1000) : "--:--"}</>;
}

function Progress({ job, startedAt, error, onReset }: {
  job?: JobSummary;
  startedAt: number | null;
  error: string | null;
  onReset: () => void;
}) {
  if (!job) return null;
  const cur = stepIndex(job);
  const failed = job.status === "failed";
  const value = Math.round((job.status === "done" ? 1 : job.progress || 0) * 100);
  return (
    <section aria-labelledby="progress-h" className={`${PANEL} p-5`} data-testid="progress">
      <div className="flex justify-between flex-wrap gap-1.5">
        <h2 id="progress-h" className="m-0 text-[15px] font-semibold text-cc-hi [overflow-wrap:anywhere]">
          {job.filename}
        </h2>
        <span className="font-mono text-[13px] text-cc-modetag">
          {MODE_LABEL[job.mode]} · JOB {job.id.slice(0, 8)}
        </span>
      </div>
      <div
        className="h-2 bg-cc-track rounded mt-3 mb-2.5"
        role="progressbar"
        aria-label="Analysis progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={value}
      >
        <div className={`h-2 rounded ${failed ? "bg-cc-red" : "bg-cc-accent"}`} style={{ width: `${value}%` }} />
      </div>
      <ol className="m-0 p-0 list-none grid grid-cols-2 sm:grid-cols-4 gap-2 text-[13px]">
        {STEPS.map((s, i) => {
          const state = failed && i === cur ? "failed" : i < cur ? "done" : i === cur ? "current" : "todo";
          const cls = { done: "text-cc-green", current: "text-cc-hi", todo: "text-cc-faint", failed: "text-cc-red" }[state];
          const mark = { done: "✓", current: "●", todo: "○", failed: "✕" }[state];
          return (
            <li key={s.key} className={cls} aria-current={state === "current" ? "step" : undefined}>
              {mark} {s.label}
              {s.key === "queued" && job.status === "queued" && job.position_in_queue ? ` (#${job.position_in_queue})` : ""}
            </li>
          );
        })}
      </ol>
      <div className="mt-3 text-[13px] text-cc-dim" aria-live="polite">
        {failed ? (
          <span className="text-cc-red">Failed: {error ?? job.error}</span>
        ) : job.status === "done" ? (
          "Done. Opening the incident…"
        ) : (
          <>
            Elapsed <Elapsed since={startedAt} /> · when it finishes, the incident page opens.
          </>
        )}
      </div>
      {failed && (
        <button
          type="button"
          onClick={onReset}
          className={`mt-3 ${OUTLINE_BTN}`}
        >
          Analyze another video
        </button>
      )}
    </section>
  );
}

// ------------------------------------------------------------------------------------------ page
export function validateFile(file: File, status?: SystemStatus): string | null {
  const ext = file.name.includes(".") ? `.${file.name.split(".").pop()!.toLowerCase()}` : "";
  const allowed = status?.upload.allowed_extensions;
  if (allowed && !allowed.includes(ext)) return `Unsupported file type "${ext || "(none)"}".`;
  const max = status?.upload.max_mb;
  if (max && file.size > max * 1024 * 1024) return `File is larger than ${max} MB.`;
  return null;
}

export function AnalyzeFootage() {
  const navigate = useNavigate();
  const { data: status } = useSystemStatus();
  const { data: timing } = useTiming();
  const [file, setFile] = useState<File | null>(null);
  const [mode, setMode] = useState<Mode>("fast");
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const job = useAnalysisJob({ onDone: (id) => navigate(`/incidents/${id}`) });

  const fileError = file ? validateFile(file, status) : null;
  const startedAt = parseLocal(job.job?.created_at);
  const types = (status?.upload.allowed_extensions ?? []).map((e) => e.slice(1).toUpperCase()).join(" · ");

  const pick = (f: File | undefined | null) => f && setFile(f);

  return (
    <div className="flex flex-col gap-5 max-w-[1080px]">
      <PageTitle>Analyze Footage</PageTitle>

      <label
        className={`flex flex-col items-center justify-center gap-3 min-h-[200px] p-6 border-2 border-dashed rounded-[10px] cursor-pointer text-center has-[:focus-visible]:outline has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-cc-accent ${
          dragOver ? "border-cc-accent bg-cc-selected" : "border-cc-btnline bg-cc-droparea"
        }`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          pick(e.dataTransfer.files?.[0]);
        }}
        data-testid="dropzone"
      >
        <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" className="text-cc-accent" aria-hidden="true">
          <path d="M12 16V4M6 10l6-6 6 6M4 20h16" />
        </svg>
        <span className="text-cc-hi font-semibold text-[16px] [overflow-wrap:anywhere]">
          {file ? file.name : "Drop a video here, or choose a file"}
        </span>
        <span className="text-cc-dim text-[13px]">
          {file
            ? `${(file.size / 2 ** 20).toFixed(1)} MB · click to choose another`
            : status
              ? `${types} — up to ${status.upload.max_mb} MB`
              : ""}
        </span>
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          className="sr-only"
          aria-label="Video file"
          onChange={(e) => pick(e.target.files?.[0])}
        />
      </label>
      {fileError && (
        <p className="m-0 text-cc-red" role="alert">
          {fileError}
        </p>
      )}

      <fieldset className="m-0 p-0 border-0 grid grid-cols-1 md:grid-cols-2 gap-5">
        <legend className="mb-3 text-[15px] font-semibold text-cc-hi">Analysis mode</legend>
        {(["fast", "accurate"] as Mode[]).map((m) => (
          <ModeCard
            key={m}
            mode={m}
            checked={mode === m}
            onPick={setMode}
            status={status}
            timing={timing}
            disabled={job.active}
          />
        ))}
      </fieldset>

      <button
        type="button"
        disabled={!file || !!fileError || job.active}
        onClick={() => file && job.submit(file, mode)}
        className="self-start min-h-[44px] px-6 rounded-lg border-0 bg-cc-button text-white font-semibold disabled:opacity-50 disabled:cursor-not-allowed"
      >
        {job.submitting ? "Uploading…" : job.active ? "Analysis running…" : "Start analysis"}
      </button>
      {job.error && !job.job && (
        <p className="m-0 text-cc-red" role="alert">
          {job.error}
        </p>
      )}

      <Progress job={job.job} startedAt={startedAt} error={job.error} onReset={job.reset} />
    </div>
  );
}
