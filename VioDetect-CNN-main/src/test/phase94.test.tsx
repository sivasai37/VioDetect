// Phase 9.4: Live Camera page, capture buffer, scheduler and ticks (no real camera: grab and fetch are stubbed).
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, renderHook, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { AppRoutes } from "@/routes";
import { useLiveFeed } from "@/hooks/useLiveFeed";
import {
  FULL_WINDOW_MS, HONEST_NOTE, RingBuffer, SOURCE_RE, chartPoints, liveForm, median, msUntilNextTick, tickFrom,
  windowUsable, type Frame, type LiveResult,
} from "@/lib/live";
import { makeIncident, makeStatus, mockFetch } from "./fixtures";

const LIVE = { busy: null, threshold: 0.713649, threshold_fitted: true, threshold_source: "live windows (validation)", mode: "fast" as const, cooldown_s: 60 };
const liveStatus = (busy: "upload_running" | "upload_waiting" | null = null) => makeStatus({ live: { ...LIVE, busy } });

const frame = (t: number, size = 10): Frame => ({ blob: new Blob([new Uint8Array(size)], { type: "image/jpeg" }), t });

function result(over: Partial<LiveResult> = {}): LiveResult {
  return {
    source: "WEBCAM-1", kind: "webcam", simulated: false, p_anomalous: 0.42, threshold: 0.713649, threshold_fitted: true,
    threshold_source: "live windows (validation)", flagged: false, top3: [{ class: "NormalVideos", p: 0.58 }],
    timeline: [], peak: null, window_s: 16, frames: 128, timing_s: { decode: 0.2, features: 9.6, head: 0.05, total: 9.9 },
    incident: null, incident_id: null, ...over,
  };
}

function renderAt(path: string) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <MemoryRouter initialEntries={[path]}>
        <AppRoutes />
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

beforeEach(() => localStorage.clear());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

// ------------------------------------------------------------------------------------------ pure logic
describe("live logic", () => {
  it("ring buffer keeps the last 16 s in capture order", () => {
    const b = new RingBuffer();
    for (let t = 0; t <= 20_000; t += 125) b.push(frame(t));
    expect(b.spanMs).toBe(16_000);
    expect(b.snapshot()[0].t).toBe(4_000);
    b.push(frame(19_990));                                                 // an encode that finished late
    const ts = b.snapshot().map((f) => f.t);
    expect(ts).toEqual([...ts].sort((a, c) => a - c));
    expect(b.bytes).toBe(b.size * 10);
    b.clear();
    expect(b.size).toBe(0);
  });

  it("window must satisfy the backend minimum (16 frames, 4 s)", () => {
    expect(windowUsable(Array.from({ length: 15 }, (_, i) => frame(i * 500)))).toBe(false);
    expect(windowUsable(Array.from({ length: 20 }, (_, i) => frame(i * 100)))).toBe(false);   // 1.9 s
    expect(windowUsable(Array.from({ length: 40 }, (_, i) => frame(i * 125)))).toBe(true);
  });

  it("cadence: previous tick finished AND interval since its start AND a full window", () => {
    const base = { now: 100_000, intervalMs: 15_000, inFlight: false, bufferSpanMs: 15_875 };
    expect(msUntilNextTick({ ...base, lastStart: null })).toBe(0);
    expect(msUntilNextTick({ ...base, lastStart: null, bufferSpanMs: 10_000 })).toBe(FULL_WINDOW_MS - 10_000);
    expect(msUntilNextTick({ ...base, lastStart: 90_000 })).toBe(5_000);
    expect(msUntilNextTick({ ...base, lastStart: 90_000, intervalMs: 10_000 })).toBe(0);
    expect(msUntilNextTick({ ...base, lastStart: 99_000, intervalMs: 0 })).toBe(0);        // back-to-back
    expect(msUntilNextTick({ ...base, lastStart: null, inFlight: true })).toBeNull();
  });

  it("form: JPEG parts in order, timestamps in ms, source, kind, sim id only for sim", () => {
    const fr = [frame(1000.4), frame(1125.6)];
    const f = liveForm(fr, "SIM-1", "sim", "Normal_Videos_003_x264");
    expect(f.getAll("frames")).toHaveLength(2);
    expect(JSON.parse(f.get("timestamps") as string)).toEqual([1000, 1126]);
    expect([f.get("source"), f.get("kind"), f.get("sim_video_id")]).toEqual(["SIM-1", "sim", "Normal_Videos_003_x264"]);
    expect(liveForm(fr, "WEBCAM-1", "webcam", "x").get("sim_video_id")).toBeNull();
  });

  it("latency, median, chart and the camera-name rule", () => {
    const t = tickFrom(result(), 50_000, 61_500);
    expect([t.captureToResultS, t.serverS]).toEqual([11.5, 9.9]);
    expect(median([3, 1, 2])).toBe(2);
    expect(median([4, 1, 2, 3])).toBe(2.5);
    expect(median([])).toBeNull();
    expect(chartPoints([1, 0], 400, 100, 2)).toBe("0.0,0.0 400.0,100.0");
    for (const ok of ["WEBCAM-1", "SIM-1", "Door cam_2.b"]) expect(SOURCE_RE.test(ok)).toBe(true);
    for (const bad of ["", "-cam", "cam/1", "x".repeat(41)]) expect(SOURCE_RE.test(bad)).toBe(false);
  });
});

// ------------------------------------------------------------------------------------------ hook (fake timers)
describe("useLiveFeed: capture, schedule, ticks", () => {
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
  );
  const grab = () => Promise.resolve(new Blob([new Uint8Array(1000)], { type: "image/jpeg" }));
  const calls = (fn: ReturnType<typeof mockFetch>) => fn.mock.calls.filter(([u]) => String(u).includes("/live/analyze"));

  it("first tick on a full 16-s window, next one 15 s after it started; result and latency kept", async () => {
    vi.useFakeTimers();
    const fetchMock = mockFetch({ "/api/v3/live/analyze": result({ flagged: true, p_anomalous: 0.9, incident: "created", incident_id: 71 }) });
    const { result: h } = renderHook(
      () => useLiveFeed({ kind: "webcam", source: "WEBCAM-1", intervalMs: 15_000, pausedReason: null, grab }),
      { wrapper },
    );
    act(() => h.current.start(null));
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(calls(fetchMock)).toHaveLength(0);                             // window not full yet
    await act(() => vi.advanceTimersByTimeAsync(6_500));
    expect(calls(fetchMock)).toHaveLength(1);
    const form = calls(fetchMock)[0][1]!.body as FormData;
    expect(form.getAll("frames").length).toBeGreaterThanOrEqual(124);
    expect(form.getAll("frames").length).toBeLessThanOrEqual(130);
    expect(form.get("kind")).toBe("webcam");
    await act(() => vi.advanceTimersByTimeAsync(10));
    expect(h.current.last?.incident_id).toBe(71);
    expect(h.current.ticks).toHaveLength(1);
    await act(() => vi.advanceTimersByTimeAsync(10_000));
    expect(calls(fetchMock)).toHaveLength(1);                             // 15-s minimum interval
    await act(() => vi.advanceTimersByTimeAsync(5_500));
    expect(calls(fetchMock)).toHaveLength(2);
    act(() => h.current.stop());
    expect(h.current.running).toBe(false);
    expect(h.current.bufferFrames).toBe(0);                               // buffer dropped on Stop
  });

  it("uploads first: paused while uploads run or wait; a 409 is shown and retried later", async () => {
    vi.useFakeTimers();
    let answer: Response | LiveResult = new Response(JSON.stringify({ busy: "gpu_busy", error: "x" }), { status: 409 });
    const fetchMock = mockFetch({ "/api/v3/live/analyze": () => answer });
    const { result: h, rerender } = renderHook(
      ({ paused }: { paused: string | null }) =>
        useLiveFeed({ kind: "webcam", source: "WEBCAM-1", intervalMs: 15_000, pausedReason: paused, grab }),
      { wrapper, initialProps: { paused: "upload_running" as string | null } },
    );
    act(() => h.current.start(null));
    await act(() => vi.advanceTimersByTimeAsync(17_000));
    expect(calls(fetchMock)).toHaveLength(0);
    expect(h.current.paused).toBe("An upload analysis is running; live analysis is paused.");
    rerender({ paused: null });
    await act(() => vi.advanceTimersByTimeAsync(500));
    expect(calls(fetchMock)).toHaveLength(1);
    await act(() => vi.advanceTimersByTimeAsync(10));
    expect(h.current.notice).toBe("The GPU is busy with another analysis.");
    await act(() => vi.advanceTimersByTimeAsync(1_000));
    expect(calls(fetchMock)).toHaveLength(1);                             // waits 3 s (not the 15-s interval)
    answer = result();
    await act(() => vi.advanceTimersByTimeAsync(3_000));
    expect(calls(fetchMock)).toHaveLength(2);
    await act(() => vi.advanceTimersByTimeAsync(10));
    expect(h.current.notice).toBeNull();
  });

  it("simulated feed end: the remaining short window is analysed once, then the feed stops", async () => {
    vi.useFakeTimers();
    const fetchMock = mockFetch({ "/api/v3/live/analyze": result({ kind: "sim", simulated: true }) });
    const { result: h } = renderHook(
      () => useLiveFeed({ kind: "sim", source: "SIM-1", intervalMs: 15_000, pausedReason: null, simVideoId: "v1", grab }),
      { wrapper },
    );
    act(() => h.current.start(null));
    await act(() => vi.advanceTimersByTimeAsync(8_000));                  // an 8-s video: never a full window
    expect(calls(fetchMock)).toHaveLength(0);
    await act(async () => {
      await h.current.finish();
    });
    expect(calls(fetchMock)).toHaveLength(1);
    expect((calls(fetchMock)[0][1]!.body as FormData).get("sim_video_id")).toBe("v1");
    expect(h.current.ended).toBe(true);
    expect(h.current.running).toBe(false);
  });
});

// ------------------------------------------------------------------------------------------ page
describe("Live Camera page", () => {
  it("honest note, tabs, settings, fitted threshold; Start needs a valid name", async () => {
    mockFetch({ "/api/v3/status": liveStatus() });
    renderAt("/live");
    expect(await screen.findByTestId("honest-note")).toHaveTextContent(HONEST_NOTE);
    expect(screen.getByRole("tab", { name: "Webcam" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("combobox", { name: "Minimum interval" })).toHaveDisplayValue("15 s (default)");
    expect(within(screen.getByRole("combobox", { name: "Minimum interval" })).getAllByRole("option").map((o) => o.textContent))
      .toEqual(["15 s (default)", "10 s", "back-to-back"]);
    expect(await screen.findByTestId("readout")).toHaveTextContent("Live threshold 0.71 (fitted on 16-s windows of validation videos");
    const start = await screen.findByRole("button", { name: "Start camera" });
    await waitFor(() => expect(start).toBeEnabled());
    fireEvent.change(screen.getByRole("textbox", { name: "Camera name" }), { target: { value: "bad/name" } });
    expect(start).toBeDisabled();
    expect(screen.getByText(/Camera name: 1–40 letters/)).toBeInTheDocument();
  });

  it("webcam starts only on Start, via the browser permission prompt; an error is shown", async () => {
    mockFetch({ "/api/v3/status": liveStatus() });
    const getUserMedia = vi.fn().mockRejectedValue(new Error("Permission denied"));
    Object.defineProperty(navigator, "mediaDevices", { value: { getUserMedia }, configurable: true });
    renderAt("/live");
    const start = await screen.findByRole("button", { name: "Start camera" });
    await waitFor(() => expect(start).toBeEnabled());
    expect(getUserMedia).not.toHaveBeenCalled();
    fireEvent.click(start);
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not start: Permission denied");
    expect(getUserMedia).toHaveBeenCalledWith({ video: { width: 320, height: 240 }, audio: false });
    expect(screen.getByTestId("rec")).toHaveTextContent("○ NOT RECORDING");
  });

  it("simulated feed tab: test videos grouped by class, ground truth and SIMULATED FEED shown", async () => {
    mockFetch({
      "/api/v3/status": liveStatus(),
      "/api/v3/live/sim/videos": [
        { id: "Normal_Videos_003_x264", class: "NormalVideos", name: "Normal_Videos_003_x264.mp4", duration_s: 30.1 },
        { id: "Robbery048_x264", class: "Robbery", name: "Robbery048_x264.mp4", duration_s: 61 },
      ],
    });
    renderAt("/live");
    fireEvent.click(await screen.findByRole("tab", { name: "Simulated CCTV feed" }));
    const select = await screen.findByTestId("sim-select");
    await waitFor(() => expect(within(select).getAllByRole("option")).toHaveLength(2));
    expect(within(select).getAllByRole("group").map((g) => g.getAttribute("label"))).toEqual(["NormalVideos", "Robbery"]);
    expect(await screen.findByTestId("sim-truth")).toHaveTextContent("Ground truth (test set): NormalVideos");
    fireEvent.change(select, { target: { value: "Robbery048_x264" } });
    expect(screen.getByTestId("sim-truth")).toHaveTextContent("Robbery");
    expect(screen.getByText("SIMULATED FEED")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "Camera name" })).toHaveValue("SIM-1");
    expect(screen.getByRole("button", { name: "Start feed" })).toBeEnabled();
  });

  it("server without live analysis: Start disabled with a reason", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });                       // no live block
    renderAt("/live");
    expect(await screen.findByText("Live analysis is not available on this server.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Start camera" })).toBeDisabled();
  });
});

describe("incident page: live source line (decision B)", () => {
  it("simulated feed incidents say so", async () => {
    const inc = makeIncident({
      filename: "SIM-1 · simulated", mode: "fast", decision_tier: "top3_only",
      details: { live: { source: "SIM-1", kind: "sim", simulated: true, window_s: 16 } },
    });
    mockFetch({ "/api/v3/status": liveStatus(), "/history/59": inc });
    renderAt("/incidents/59");
    expect(await screen.findByTestId("live-source")).toHaveTextContent("Simulated feed (a stored test video, not a real camera) · SIM-1");
  });

  it("webcam incidents say Live camera; uploads have no source line", async () => {
    const inc = makeIncident({ mode: "fast", decision_tier: "top3_only", details: { live: { source: "WEBCAM-1", kind: "webcam", simulated: false } } });
    mockFetch({ "/api/v3/status": liveStatus(), "/history/59": inc });
    const r = renderAt("/incidents/59");
    expect(await screen.findByTestId("live-source")).toHaveTextContent("Live camera · WEBCAM-1");
    r.unmount();
    mockFetch({ "/api/v3/status": liveStatus(), "/history/59": makeIncident() });
    renderAt("/incidents/59");
    await screen.findByTestId("answer");
    expect(screen.queryByTestId("live-source")).not.toBeInTheDocument();
  });
});
