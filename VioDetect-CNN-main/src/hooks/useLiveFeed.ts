import { useCallback, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { consoleApi } from "@/api/consoleApi";
import {
  BUSY_TEXT,
  CAPTURE_FPS,
  FRAME_H,
  FRAME_W,
  HIDDEN_TEXT,
  HISTORY,
  JPEG_QUALITY,
  RingBuffer,
  liveForm,
  lowFpsText,
  msUntilNextTick,
  tickFrom,
  windowHealthy,
  windowUsable,
  type LiveResult,
  type Tick,
} from "@/lib/live";

export type LiveKind = "webcam" | "sim";

/** Draw the current video frame at 320x240 and encode it as JPEG (quality 0.85). */
export function canvasGrab(video: HTMLVideoElement, canvas: HTMLCanvasElement): Promise<Blob | null> {
  if (video.readyState < 2 || video.paused || video.ended) return Promise.resolve(null);
  const ctx = canvas.getContext("2d");
  if (!ctx) return Promise.resolve(null);
  ctx.drawImage(video, 0, 0, FRAME_W, FRAME_H);
  return new Promise((res) => canvas.toBlob((b) => res(b), "image/jpeg", JPEG_QUALITY));
}

export interface LiveFeedOptions {
  kind: LiveKind;
  source: string;
  intervalMs: number;
  simVideoId?: string;
  /** Uploads first (decision 2): while set, no tick is sent. From /api/v3/status live.busy. */
  pausedReason: string | null;
  /** Tests inject these; the page uses the video element and a canvas. */
  grab?: () => Promise<Blob | null>;
  now?: () => number;
}

export interface LiveFeedState {
  running: boolean;
  inFlight: boolean;
  last: LiveResult | null;
  ticks: Tick[];
  notice: string | null; // the last tick's busy (409) or error text
  paused: string | null; // uploads first: why no tick is sent now
  hidden: boolean; // 9.5: tab hidden -> capture and ticks paused, buffer dropped
  lowFps: string | null; // 9.5: buffer below MIN_TICK_FRAMES -> tick held back
  bufferFrames: number;
  bufferSpanS: number;
  bufferKB: number;
  nextTickInS: number | null;
  ended: boolean;
}

const EMPTY: LiveFeedState = {
  running: false, inFlight: false, last: null, ticks: [], notice: null, paused: null, hidden: false, lowFps: null,
  bufferFrames: 0, bufferSpanS: 0, bufferKB: 0, nextTickInS: null, ended: false,
};
const RETRY_MS = 3000; // after a 409 or an error, before the next try

const isHidden = () => typeof document !== "undefined" && document.visibilityState === "hidden";

/**
 * Capture at 8 fps into a 16-s ring buffer and send it as a tick when due (decision 1).
 * 9.5: while the tab is hidden the browser throttles timers (about 1 fps, ticks delayed by a minute or more), so
 * capture stops, the buffer is dropped and the tab title says monitoring is paused; after the tab is shown again a
 * fresh full window is collected. A tick is never sent from a buffer below MIN_TICK_FRAMES per 16 s.
 * ``start(video)`` starts capturing from a playing video element; ``stop()`` drops the buffer.
 */
export function useLiveFeed(opts: LiveFeedOptions) {
  const qc = useQueryClient();
  const [st, setSt] = useState<LiveFeedState>(EMPTY);
  const buf = useRef(new RingBuffer());
  const run = useRef(0); // increments on start/stop: late answers of an old run are ignored
  const timers = useRef<number[]>([]);
  const inFlight = useRef(false);
  const lastStart = useRef<number | null>(null);
  const retryAt = useRef(0);
  const lastAnalysedT = useRef(0);
  const onVisibility = useRef<(() => void) | null>(null);
  const savedTitle = useRef<string | null>(null);
  const o = useRef(opts);
  o.current = opts;
  const now = () => (o.current.now ?? Date.now)();

  const clearTimers = () => {
    timers.current.forEach((t) => window.clearInterval(t));
    timers.current = [];
    if (onVisibility.current) document.removeEventListener("visibilitychange", onVisibility.current);
    onVisibility.current = null;
    if (savedTitle.current != null) document.title = savedTitle.current;
    savedTitle.current = null;
  };

  const sendTick = useCallback(async (myRun: number) => {
    const frames = buf.current.snapshot();
    if (!windowUsable(frames) || inFlight.current) return;
    if (!windowHealthy(frames)) {
      const spanS = (frames[frames.length - 1].t - frames[0].t) / 1000;
      if (run.current === myRun) setSt((s) => ({ ...s, lowFps: lowFpsText(frames.length, spanS) }));
      return;
    }
    inFlight.current = true;
    const prevStart = lastStart.current;
    lastStart.current = now();
    setSt((s) => ({ ...s, inFlight: true }));
    const { kind, source, simVideoId } = o.current;
    let notice: string | null = null;
    let result: LiveResult | null = null;
    try {
      const r = await consoleApi.liveAnalyze(liveForm(frames, source, kind, simVideoId));
      if (r.ok && r.result) result = r.result;
      else {
        lastStart.current = prevStart; // nothing was analysed: retry after RETRY_MS, not a full interval
        notice = (r.busy ? BUSY_TEXT[r.busy] : null) ?? r.error ?? "Live analysis failed";
        retryAt.current = now() + RETRY_MS;
      }
    } catch (e) {
      lastStart.current = prevStart;
      notice = `Backend unreachable: ${e instanceof Error ? e.message : String(e)}`;
      retryAt.current = now() + RETRY_MS;
    }
    inFlight.current = false;
    if (run.current !== myRun) return;
    if (result) {
      lastAnalysedT.current = frames[frames.length - 1].t;
      const tick = tickFrom(result, frames[frames.length - 1].t, now());
      if (result.incident === "created") qc.invalidateQueries({ queryKey: ["incidents"] });
      setSt((s) => ({ ...s, inFlight: false, last: result, notice: null, lowFps: null, ticks: [...s.ticks, tick].slice(-HISTORY) }));
    } else {
      setSt((s) => ({ ...s, inFlight: false, notice }));
    }
  }, [qc]);

  const stop = useCallback(() => {
    run.current += 1;
    clearTimers();
    buf.current.clear();
    inFlight.current = false;
    lastStart.current = null;
    setSt((s) => ({
      ...s, running: false, inFlight: false, hidden: false, lowFps: null, nextTickInS: null, bufferFrames: 0, bufferSpanS: 0,
      bufferKB: 0,
    }));
  }, []);

  const start = useCallback((video: HTMLVideoElement | null) => {
    stop();
    const myRun = run.current;
    const canvas = document.createElement("canvas");
    canvas.width = FRAME_W;
    canvas.height = FRAME_H;
    const grab = o.current.grab ?? (() => (video ? canvasGrab(video, canvas) : Promise.resolve(null)));
    lastAnalysedT.current = 0;
    retryAt.current = 0;
    setSt({ ...EMPTY, running: true, hidden: isHidden() });

    const visibility = () => {
      if (run.current !== myRun) return;
      const hidden = isHidden();
      if (hidden) {
        buf.current.clear(); // frames from before the pause would leave a hole in the window
        if (savedTitle.current == null) savedTitle.current = document.title;
        document.title = `⏸ ${HIDDEN_TEXT}`;
      } else if (savedTitle.current != null) {
        document.title = savedTitle.current;
        savedTitle.current = null;
      }
      setSt((s) => ({ ...s, hidden, lowFps: null, bufferFrames: buf.current.size, bufferSpanS: 0, bufferKB: 0 }));
    };
    onVisibility.current = visibility;
    document.addEventListener("visibilitychange", visibility);
    if (isHidden()) visibility();

    const capture = window.setInterval(async () => {
      if (isHidden()) return;
      const t = now();
      const blob = await grab();
      if (run.current !== myRun || !blob || isHidden()) return;
      buf.current.push({ blob, t });
    }, 1000 / CAPTURE_FPS);

    const schedule = window.setInterval(() => {
      if (run.current !== myRun) return;
      const b = buf.current;
      const t = now();
      const paused = o.current.pausedReason;
      if (isHidden()) {
        setSt((s) => ({ ...s, hidden: true, nextTickInS: null }));
        return;
      }
      const wait = msUntilNextTick({
        now: t, lastStart: lastStart.current, intervalMs: o.current.intervalMs, inFlight: inFlight.current,
        bufferSpanMs: b.spanMs,
      });
      const retry = Math.max(0, retryAt.current - t);
      setSt((s) => ({
        ...s,
        bufferFrames: b.size, bufferSpanS: b.spanMs / 1000, bufferKB: b.bytes / 1024,
        nextTickInS: wait == null ? null : Math.max(wait, retry) / 1000,
        paused: paused ? BUSY_TEXT[paused] ?? "Live analysis is paused." : null,
      }));
      if (paused || wait == null || wait > 0 || retry > 0) return;
      const frames = b.snapshot();
      if (!windowHealthy(frames)) {
        setSt((s) => ({ ...s, lowFps: lowFpsText(frames.length, b.spanMs / 1000) }));
        return;
      }
      void sendTick(myRun);
    }, 250);
    timers.current = [capture, schedule];
  }, [sendTick, stop]);

  /** Simulated feed reached its end: analyse what is left once (short videos), then stop capturing. */
  const finish = useCallback(async () => {
    const myRun = run.current;
    clearTimers();
    const frames = buf.current.snapshot();
    const fresh = frames.length && frames[frames.length - 1].t > lastAnalysedT.current;
    if (fresh && !o.current.pausedReason && !isHidden()) {
      while (inFlight.current) await new Promise((r) => setTimeout(r, 100));
      if (run.current === myRun) await sendTick(myRun);
    }
    if (run.current === myRun) {
      buf.current.clear();
      setSt((s) => ({ ...s, running: false, ended: true, hidden: false, nextTickInS: null, bufferFrames: 0, bufferSpanS: 0, bufferKB: 0 }));
    }
  }, [sendTick]);

  useEffect(() => stop, [stop]); // leaving the page drops the buffer and stops the timers

  const reset = useCallback(() => setSt(EMPTY), []);
  return { ...st, start, stop, finish, reset };
}
