// Phase 9.5 fix: hidden-tab pause, no ticks from a degraded (low frame rate) buffer, frames per tick shown.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, renderHook, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { AppRoutes } from "@/routes";
import { useLiveFeed } from "@/hooks/useLiveFeed";
import { HIDDEN_TEXT, MIN_TICK_FRAMES, tickFrom, windowHealthy, type Frame, type LiveResult } from "@/lib/live";
import { makeStatus, mockFetch } from "./fixtures";

const LIVE = { busy: null, threshold: 0.713649, threshold_fitted: true, threshold_source: "live windows (validation)", mode: "fast" as const, cooldown_s: 60 };

function result(over: Partial<LiveResult> = {}): LiveResult {
  return {
    source: "WEBCAM-1", kind: "webcam", simulated: false, p_anomalous: 0.42, threshold: 0.713649, threshold_fitted: true,
    threshold_source: "live windows (validation)", flagged: false, top3: [], timeline: [], peak: null, window_s: 16,
    frames: 128, timing_s: { decode: 0.2, features: 9.6, head: 0.05, total: 9.9 }, incident: null, incident_id: null, ...over,
  };
}

/** n frames evenly over spanMs. */
const frames = (n: number, spanMs: number): Frame[] =>
  Array.from({ length: n }, (_, i) => ({ blob: new Blob([new Uint8Array(4)]), t: (i * spanMs) / Math.max(1, n - 1) }));

let visibility: DocumentVisibilityState = "visible";
const setVisibility = (v: DocumentVisibilityState) => {
  visibility = v;
  document.dispatchEvent(new Event("visibilitychange"));
};

beforeEach(() => {
  visibility = "visible";
  Object.defineProperty(document, "visibilityState", { configurable: true, get: () => visibility });
  document.title = "VioDetect";
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("frame-rate rule", () => {
  it(`a full window needs at least ${MIN_TICK_FRAMES} frames; a short last window counts pro rata`, () => {
    expect(windowHealthy(frames(128, 16_000))).toBe(true);
    expect(windowHealthy(frames(100, 16_000))).toBe(true);
    expect(windowHealthy(frames(99, 16_000))).toBe(false);
    expect(windowHealthy(frames(45, 15_500))).toBe(false); // ~3 fps, seen on the webcam in 9.5
    expect(windowHealthy(frames(17, 16_000))).toBe(false); // 1 fps: hidden tab
    expect(windowHealthy(frames(64, 8_000))).toBe(true); // end of a short test video at 8 fps
    expect(windowHealthy(frames(40, 8_000))).toBe(false);
    expect(windowHealthy(frames(10, 2_000))).toBe(false); // below the backend minimum anyway
  });

  it("a tick keeps the frame count and window length", () => {
    const t = tickFrom(result({ frames: 126, window_s: 15.75 }), 1000, 12_000);
    expect(t.frames).toBe(126);
    expect(t.windowS).toBe(15.75);
  });
});

describe("useLiveFeed: hidden tab and degraded buffer", () => {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  );
  const blob = () => new Blob([new Uint8Array(1000)], { type: "image/jpeg" });
  const calls = (fn: ReturnType<typeof mockFetch>) => fn.mock.calls.filter(([u]) => String(u).includes("/live/analyze"));

  it("low frame rate: no tick is sent and the reason is shown; full rate again -> ticks resume", async () => {
    vi.useFakeTimers();
    const fetchMock = mockFetch({ "/api/v3/live/analyze": result() });
    let n = 0;
    let slow = true;
    const grab = () => Promise.resolve(!slow || n++ % 3 === 0 ? blob() : null); // about 2.7 fps while slow
    const { result: h } = renderHook(
      () => useLiveFeed({ kind: "webcam", source: "WEBCAM-1", intervalMs: 15_000, pausedReason: null, grab }),
      { wrapper },
    );
    act(() => h.current.start(null));
    await act(() => vi.advanceTimersByTimeAsync(20_000));
    expect(calls(fetchMock)).toHaveLength(0);
    expect(h.current.lowFps).toMatch(/^Low frame rate: \d+ frames in 1\d\.\d s \(needs at least 100 per 16 s\); tick not sent\.$/);
    slow = false;
    await act(() => vi.advanceTimersByTimeAsync(14_000)); // the old slow frames age out of the 16-s window
    expect(calls(fetchMock)).toHaveLength(1);
    // pro rata: a 15.5-s window needs 100 * 15.5 / 16 = 97 frames
    expect((calls(fetchMock)[0][1]!.body as FormData).getAll("frames").length).toBeGreaterThanOrEqual(97);
    await act(() => vi.advanceTimersByTimeAsync(10));
    expect(h.current.lowFps).toBeNull();
    expect(h.current.ticks[0].frames).toBe(128);
  });

  it("hidden tab: capture and ticks stop, buffer dropped, title warns; shown again -> a fresh full window", async () => {
    vi.useFakeTimers();
    const fetchMock = mockFetch({ "/api/v3/live/analyze": result() });
    const grab = () => Promise.resolve(blob());
    const { result: h } = renderHook(
      () => useLiveFeed({ kind: "webcam", source: "WEBCAM-1", intervalMs: 15_000, pausedReason: null, grab }),
      { wrapper },
    );
    act(() => h.current.start(null));
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(h.current.bufferFrames).toBeGreaterThan(70);
    act(() => setVisibility("hidden"));
    expect(h.current.hidden).toBe(true);
    expect(h.current.bufferFrames).toBe(0);
    expect(document.title).toBe(`⏸ ${HIDDEN_TEXT}`);
    await act(() => vi.advanceTimersByTimeAsync(60_000));
    expect(calls(fetchMock)).toHaveLength(0);
    expect(h.current.bufferFrames).toBe(0);
    act(() => setVisibility("visible"));
    expect(h.current.hidden).toBe(false);
    expect(document.title).toBe("VioDetect");
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(calls(fetchMock)).toHaveLength(0); // waits for a full window after the pause
    await act(() => vi.advanceTimersByTimeAsync(6_000));
    expect(calls(fetchMock)).toHaveLength(1);
    act(() => setVisibility("hidden"));
    act(() => h.current.stop());
    expect(document.title).toBe("VioDetect"); // Stop restores the title
    expect(h.current.hidden).toBe(false);
  });

  it("simulated feed ending while hidden sends nothing", async () => {
    vi.useFakeTimers();
    const fetchMock = mockFetch({ "/api/v3/live/analyze": result({ kind: "sim", simulated: true }) });
    const grab = () => Promise.resolve(blob());
    const { result: h } = renderHook(
      () => useLiveFeed({ kind: "sim", source: "SIM-1", intervalMs: 15_000, pausedReason: null, simVideoId: "v1", grab }),
      { wrapper },
    );
    act(() => h.current.start(null));
    await act(() => vi.advanceTimersByTimeAsync(8_000));
    act(() => setVisibility("hidden"));
    await act(async () => {
      await h.current.finish();
    });
    expect(calls(fetchMock)).toHaveLength(0);
    expect(h.current.ended).toBe(true);
  });
});

describe("Live Camera page", () => {
  it("latency panel has a frames-per-tick row and states the minimum", async () => {
    mockFetch({ "/api/v3/status": makeStatus({ live: LIVE }) });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={["/live"]}>
          <AppRoutes />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    const panel = await screen.findByTestId("latency");
    expect(panel).toHaveTextContent("Frames per tick");
    expect(screen.getByTestId("frames-last")).toHaveTextContent("—");
    expect(panel).toHaveTextContent(`a tick needs at least ${MIN_TICK_FRAMES}`);
    expect(screen.queryByTestId("live-hidden")).toBeNull(); // only while running and hidden
  });
});
