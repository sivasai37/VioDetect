import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes } from "@/routes";
import { stepIndex, timingText, validateFile } from "@/pages/console/AnalyzeFootage";
import { ACTIVE_JOB_KEY } from "@/hooks/useConsole";
import { legacyIncident, makeIncident, makeStatus, makeTiming, mockFetch } from "./fixtures";
import type { JobSummary } from "@/types/console";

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

const job = (over: Partial<JobSummary> = {}): JobSummary => ({
  id: "abcdef1234567890",
  filename: "Normal_Videos_003_x264.mp4",
  mode: "fast",
  status: "running",
  stage: "features",
  progress: 0.5,
  error: null,
  detection_id: null,
  created_at: "2026-12-06 19:25:16",
  started_at: "2026-12-06 19:25:16",
  finished_at: null,
  position_in_queue: null,
  ...over,
});

beforeEach(() => localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

describe("Monitoring Wall", () => {
  const rows = [
    makeIncident({ id: 63, mode: "fast", decision_tier: "top3_only", confidence_score: 1 }),
    makeIncident({ id: 62, decision_tier: "group", group_label: "Theft", confidence_score: 0.79, snapshot_url: null }),
    makeIncident({ id: 61, primary_prediction: "Non-Violent", severity: "REVIEW", mode: "fast" }),
    legacyIncident(54),
  ];

  it("shows v3 incidents as tiles with real snapshots, hides legacy rows", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history": rows, "/api/v3/jobs": [] });
    renderAt("/");
    const tiles = await screen.findAllByTestId("wall-tile");
    expect(tiles).toHaveLength(3);
    expect(screen.getByText("RECENT INCIDENTS · v3 ANALYSES ONLY · 3")).toBeInTheDocument();
    const first = tiles[0];
    expect(first).toHaveAttribute("href", "/incidents/63");
    expect(within(first).getByText("SRC-0063")).toBeInTheDocument();
    expect(within(first).getByText("Suspicious activity")).toBeInTheDocument();
    expect(within(first).getByText("PEAK 00:42")).toBeInTheDocument();
    expect(within(first).getByRole("img")).toHaveAttribute("src", "http://127.0.0.1:5000/history/59/snapshot");
    expect(within(tiles[1]).getByText("no snapshot")).toBeInTheDocument();
    expect(within(tiles[1]).getByText("Group: Theft")).toBeInTheDocument();
    expect(within(tiles[2]).getByText("REVIEW")).toBeInTheDocument();
    expect(screen.queryByText("SRC-0054")).not.toBeInTheDocument();          // legacy row nowhere on the wall
    expect(screen.getByRole("heading", { name: /INCIDENT FEED/ })).toBeInTheDocument();
  });

  it("empty state when there are only legacy rows", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history": [legacyIncident()], "/api/v3/jobs": [] });
    renderAt("/");
    expect(await screen.findByText(/No v3 analyses yet/)).toBeInTheDocument();
    expect(screen.queryByTestId("wall-tile")).not.toBeInTheDocument();
  });

  it("queue box shows the running job and recent jobs", async () => {
    const st = makeStatus({
      queue: { queued: 1, running: { id: "j", filename: "clip.mp4", mode: "accurate", stage: "features", progress: 0.4, started_at: null } },
    });
    mockFetch({
      "/api/v3/status": st,
      "/history": [],
      "/api/v3/jobs": [job({ id: "j2", status: "done", detection_id: 7, filename: "done.mp4" })],
    });
    renderAt("/");
    const box = await screen.findByTestId("queue-box");
    expect(await within(box).findByText("clip.mp4")).toBeInTheDocument();
    expect(within(box).getByRole("progressbar")).toHaveAttribute("aria-valuenow", "40");
    expect(within(box).getByText("1 waiting")).toBeInTheDocument();
    expect(await within(box).findByRole("link", { name: "done.mp4" })).toHaveAttribute("href", "/incidents/7");
  });
});

describe("Analyze Footage", () => {
  it("mode cards: thresholds per mode, test-set rates and measured times, all from data", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/api/v3/timing": makeTiming() });
    renderAt("/analyze");
    const fast = await screen.findByTestId("mode-fast");
    const acc = screen.getByTestId("mode-accurate");
    await waitFor(() => expect(fast).toHaveTextContent("p ≥ 0.71"));
    expect(acc).toHaveTextContent("p ≥ 0.75");
    expect(fast).toHaveTextContent("caught 92% of crimes at 10% false alarms");
    expect(acc).toHaveTextContent("caught 94% of crimes at 7% false alarms");
    await waitFor(() =>
      expect(screen.getByTestId("timing-fast")).toHaveTextContent("Typical time here: 14.7 s (median of 3 runs after the warm-up fix)"),
    );
    expect(screen.getByTestId("timing-fast")).toHaveTextContent("Runs before the warm-up fix: 47.8 s (1)");
    expect(screen.getByTestId("timing-accurate")).toHaveTextContent("No timed run with the model already loaded yet.");
    expect(screen.getByTestId("timing-accurate")).toHaveTextContent("2 earlier runs not counted");
    expect(screen.getByTestId("timing-accurate")).toHaveTextContent("Not loaded yet");
    expect(within(fast).getByRole("radio")).toBeChecked();                      // fast is the default
  });

  it("validates the file, uploads in the chosen mode, shows progress, opens the incident when done", async () => {
    let polls = 0;
    const fetchMock = mockFetch({
      "/api/v3/status": makeStatus(),
      "/api/v3/timing": makeTiming(),
      "/api/v3/analyze": { job_id: "abcdef1234567890", status: "queued", mode: "accurate", position_in_queue: 1 },
      "/api/v3/jobs/abcdef1234567890": () =>
        ++polls < 2 ? job({ mode: "accurate" }) : job({ mode: "accurate", status: "done", progress: 1, detection_id: 64 }),
      "/history/64": makeIncident({ id: 64, filename: "Normal_Videos_003_x264.mp4" }),
      "/history": [],
    });
    renderAt("/analyze");
    await screen.findByText(/up to 500 MB/);
    const input = screen.getByLabelText("Video file");
    fireEvent.change(input, { target: { files: [new File(["x"], "notes.txt")] } });
    expect(await screen.findByRole("alert")).toHaveTextContent('Unsupported file type ".txt"');
    expect(screen.getByRole("button", { name: "Start analysis" })).toBeDisabled();

    fireEvent.change(input, { target: { files: [new File(["x"], "Normal_Videos_003_x264.mp4")] } });
    fireEvent.click(within(screen.getByTestId("mode-accurate")).getByRole("radio"));
    fireEvent.click(screen.getByRole("button", { name: "Start analysis" }));

    expect(await screen.findByTestId("progress")).toHaveTextContent("ACCURATE · JOB abcdef12");
    const [, init] = fetchMock.mock.calls.find(([u]) => String(u).endsWith("/api/v3/analyze"))!;
    expect((init!.body as FormData).get("mode")).toBe("accurate");
    expect(await screen.findByRole("heading", { level: 1, name: /^Incident SRC-0064/ }, { timeout: 4000 })).toBeInTheDocument();
    expect(localStorage.getItem(ACTIVE_JOB_KEY)).toBeNull();
  });

  it("resumes a running job after a reload", async () => {
    localStorage.setItem(ACTIVE_JOB_KEY, "abcdef1234567890");
    mockFetch({
      "/api/v3/status": makeStatus(),
      "/api/v3/timing": makeTiming(),
      "/api/v3/jobs/abcdef1234567890": job({ stage: "decode", progress: 0.05 }),
    });
    renderAt("/analyze");
    const p = await screen.findByTestId("progress");
    expect(within(p).getByText(/READING VIDEO/)).toHaveAttribute("aria-current", "step");
    expect(screen.getByRole("button", { name: "Analysis running…" })).toBeDisabled();
  });

  it("failed job shows the error and a way to start over", async () => {
    localStorage.setItem(ACTIVE_JOB_KEY, "abcdef1234567890");
    mockFetch({
      "/api/v3/status": makeStatus(),
      "/api/v3/timing": makeTiming(),
      "/api/v3/jobs/abcdef1234567890": job({ status: "failed", error: "ValueError: Could not read this video file" }),
    });
    renderAt("/analyze");
    expect(await screen.findByText(/Failed: ValueError: Could not read this video file/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Analyze another video" }));
    await waitFor(() => expect(screen.queryByTestId("progress")).not.toBeInTheDocument());
  });
});

describe("Analyze helpers", () => {
  it("steps", () => {
    expect(stepIndex(job({ status: "queued", stage: null }))).toBe(0);
    expect(stepIndex(job({ stage: "decode" }))).toBe(1);
    expect(stepIndex(job({ stage: "head" }))).toBe(3);
    expect(stepIndex(job({ status: "done" }))).toBe(4);
  });

  it("file checks use the server's rules", () => {
    const st = makeStatus();
    expect(validateFile(new File(["x"], "a.MP4"), st)).toBeNull();
    const big = new File(["x"], "a.mp4");
    Object.defineProperty(big, "size", { value: 501 * 2 ** 20 });
    expect(validateFile(big, st)).toBe("File is larger than 500 MB.");
  });

  it("timing text with cold accurate runs", () => {
    const t = makeTiming();
    t.accurate.warm = { n: 2, median_s: 94.2, min_s: 92, max_s: 96.4 };
    t.accurate.cold = { n: 2, median_s: 195.6, min_s: 183.929, max_s: 207.197 };
    t.accurate.unknown = { n: 0 };
    expect(timingText(t, "accurate")).toEqual([
      "Typical time here: 94.2 s (median of 2 runs with the model already loaded)",
      "Runs that also loaded the model: 184–207 s (2), not in the typical time.",
    ]);
    expect(timingText(undefined, "fast")).toEqual([]);
  });
});
