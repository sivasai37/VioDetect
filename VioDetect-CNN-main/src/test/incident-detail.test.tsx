import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes } from "@/routes";
import { exportPayload } from "@/pages/console/IncidentDetail";
import { legacyIncident, makeIncident, makeStatus, mockFetch } from "./fixtures";
import type { Incident } from "@/types/console";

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

afterEach(() => vi.unstubAllGlobals());

const withDetails = (over: Partial<Incident> = {}) =>
  makeIncident({
    details: {
      binary: { p_anomalous: 0.994, violent: true, threshold: 0.7530199767111578 },
      video: { duration_s: 61, fps: 30, frames: 1830 },
      snapshot: { frame: 1290, t: 43 },
      model_loaded_in_job: true,
    },
    ground_truth: { class: "Robbery", split: "UCF-Crime Anomaly_Test", video_id: "Robbery102_x264" },
    ...over,
  });

describe("Incident Detail", () => {
  it("player with overlays, timeline that seeks, report, top-3, snapshot, ground truth", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": withDetails() });
    renderAt("/incidents/59");
    expect(await screen.findByRole("heading", { level: 1, name: "Incident SRC-0059" })).toBeInTheDocument();
    expect(await screen.findByTestId("incident-file")).toHaveTextContent("Robbery102_x264.mp4");
    const video = screen.getByLabelText("Stored video Robbery102_x264.mp4");
    expect(video).toHaveAttribute("src", "http://127.0.0.1:5000/history/59/video");
    expect(screen.getByTestId("playback")).toHaveTextContent("▶ PLAYBACK 00:00 / 01:01");

    const bars = within(screen.getByTestId("timeline")).getAllByRole("button");
    expect(bars).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: /score 1.00, peak/ }));
    expect(screen.getByTestId("playback")).toHaveTextContent("▶ PLAYBACK 00:42 / 01:01");
    expect(screen.getByText("PEAK 00:42–00:44")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Jump to peak (00:42)" }));

    expect(screen.getByTestId("answer")).toHaveTextContent("Stealing 66%");
    expect(screen.getByText("Answer · class (calibrated)")).toBeInTheDocument();
    expect(screen.getByTestId("flag-line")).toHaveTextContent("Flagged violent / crime: p = 0.99 (threshold 0.75)");
    expect(screen.getByTestId("ground-truth")).toHaveTextContent("Ground truth (test set): Robbery");
    expect(screen.getByRole("heading", { name: "Top-3 classes" })).toBeInTheDocument();
    expect(screen.getByAltText("Peak frame of SRC-0059")).toHaveAttribute("src", "http://127.0.0.1:5000/history/59/snapshot");
    expect(screen.getAllByText("Peak frame · 00:43")).toHaveLength(2);   // facts + print-only figure
    expect(screen.getByText("207.2 s (incl. model load)")).toBeInTheDocument();
  });

  it("uncertain answer: 'Uncertain · most likely Shooting (38%)', no bare percentage", async () => {
    const inc = withDetails({
      id: 60,
      filename: "videoplayback_7.mp4",
      decision_tier: "uncertain",
      detected_category: "Shooting",
      confidence_score: 0.38,
      top3: [
        { class: "Shooting", p: 0.378 },
        { class: "Explosion", p: 0.317 },
        { class: "Assault", p: 0.073 },
      ],
      ground_truth: null,
    });
    mockFetch({ "/api/v3/status": makeStatus(), "/history/60": inc });
    renderAt("/incidents/60");
    expect(await screen.findByTestId("answer")).toHaveTextContent(/^Uncertain · most likely Shooting \(38%\)$/);
    expect(screen.queryByTestId("ground-truth")).not.toBeInTheDocument();     // not a known test video
  });

  it("fast mode: top-3 is labelled 'Possible classes (not confirmed)', flag p from the stored confidence", async () => {
    const inc = makeIncident({ id: 63, mode: "fast", decision_tier: "top3_only", confidence_score: 0.99, details: null });
    mockFetch({ "/api/v3/status": makeStatus(), "/history/63": inc });
    renderAt("/incidents/63");
    expect(await screen.findByRole("heading", { name: "Possible classes (not confirmed)" })).toBeInTheDocument();
    expect(screen.getByTestId("answer")).toHaveTextContent("Suspicious activity 99%");
    expect(screen.getByTestId("flag-line")).toHaveTextContent("p = 0.99 (threshold 0.71)");   // fast threshold
  });

  it("accurate row from before 8.3 says the flag p was not recorded", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": makeIncident({ details: null }) });
    renderAt("/incidents/59");
    expect(await screen.findByTestId("flag-line")).toHaveTextContent("not recorded (analysed before 8.3). Threshold 0.75");
  });

  it("legacy row: no player, LEGACY tag", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/54": legacyIncident(54) });
    renderAt("/incidents/54");
    expect(await screen.findByText("No stored video: legacy CNN record.")).toBeInTheDocument();
    expect(screen.getByText("LEGACY")).toBeInTheDocument();
    expect(screen.queryByTestId("timeline")).not.toBeInTheDocument();
  });

  it("delete asks for confirmation; cancel keeps it, confirm deletes and returns to the wall", async () => {
    const fetchMock = mockFetch({
      "/api/v3/status": makeStatus(),
      "/api/v3/jobs": [],
      "/history/59": (_u: string, init?: RequestInit) =>
        init?.method === "DELETE" ? { message: "ok", deleted_files: { videos: 1, snapshots: 1 } } : withDetails(),
      "/history": [],
    });
    const deletes = () => fetchMock.mock.calls.filter(([, i]) => (i as RequestInit | undefined)?.method === "DELETE");
    renderAt("/incidents/59");
    fireEvent.click(await screen.findByRole("button", { name: "Delete incident" }));
    const dialog = await screen.findByRole("alertdialog");
    expect(dialog).toHaveTextContent("Delete SRC-0059?");
    expect(dialog).toHaveTextContent("the stored video and its snapshot stored on D:");
    expect(dialog).toHaveTextContent("cannot be undone");
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("alertdialog")).not.toBeInTheDocument());
    expect(deletes()).toHaveLength(0);

    fireEvent.click(screen.getByRole("button", { name: "Delete incident" }));
    fireEvent.click(within(await screen.findByRole("alertdialog")).getByRole("button", { name: "Delete permanently" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Monitoring Wall" })).toBeInTheDocument();
    expect(deletes()).toHaveLength(1);
  });

  it("print and export JSON", async () => {
    const print = vi.fn();
    vi.stubGlobal("print", print);
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    const createObjectURL = vi.fn(() => "blob:x");
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL: vi.fn() }));
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": withDetails() });
    renderAt("/incidents/59");
    fireEvent.click(await screen.findByRole("button", { name: "Print" }));
    expect(print).toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Export JSON" }));
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(click).toHaveBeenCalledTimes(1);
    click.mockRestore();
    const p = exportPayload(withDetails(), new Date("2026-12-06T18:00:00Z"));
    expect(p.incident_id).toBe("SRC-0059");
    expect(p.exported_at).toBe("2026-12-06T18:00:00.000Z");
    expect(p.details?.binary?.p_anomalous).toBe(0.994);
  });

  it("unknown id shows not found", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/incidents/999");
    expect(await screen.findByText(/Incident not found/)).toBeInTheDocument();
  });
});
