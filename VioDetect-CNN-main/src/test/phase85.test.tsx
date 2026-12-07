// Phase 8.5: fixes from the 8.3 + 8.4 browser check, cleanup, landing page, accessibility.
import { afterEach, describe, expect, it, vi } from "vitest";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes } from "@/routes";
import { UNPLAYABLE_TEXT } from "@/pages/console/IncidentDetail";
import { isNumericValue } from "@/pages/console/OperationsDashboard";
import { CRIME_CLASSES, MEASURED } from "@/pages/console/About";
import { timelineClock, timelineLabels, videoPlayable } from "@/lib/incident";
import { makeIncident, makeStatus, makeTiming, mockFetch } from "./fixtures";
import type { TimelineSegment } from "@/types/console";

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

/** n equal segments over `dur` seconds, peak at index `peak`. */
const segs = (n: number, dur: number, peak = 0): TimelineSegment[] =>
  Array.from({ length: n }, (_, i) => ({
    segment: i,
    score: i === peak ? 1 : 0.1,
    t_start: (i * dur) / n,
    t_end: ((i + 1) * dur) / n,
  }));

// ------------------------------------------------------------------------------------------ item 4
describe("timeline labels (item 4)", () => {
  it("4 s video, 16 segments: one decimal, no repeated label", () => {
    const labels = timelineLabels(segs(16, 4, 5));
    const shown = labels.filter(Boolean);
    expect(new Set(shown).size).toBe(shown.length);
    expect(shown).not.toContain("00:00");
    expect(labels[0]).toBe("0.0");
    expect(labels[5]).toBe("1.3 s ▲");             // the peak always shows, with unit and marker
    expect(timelineClock(segs(16, 4))(1.25)).toBe("1.3 s");
  });

  it("4 s video, 4 segments (the reported case): 0.0 1.0 2.0 3.0, not 00:00 00:00 00:01 00:01", () => {
    expect(timelineLabels(segs(4, 4, 3))).toEqual(["0.0", "1.0", "2.0", "3.0 s ▲"]);
  });

  it("long video keeps mm:ss and blanks a label that would repeat the previous one", () => {
    const s = segs(4, 61, 2);
    expect(timelineLabels(s)).toEqual(["00:00", "00:15", "00:30 ▲", "00:45"]);
    const dup: TimelineSegment[] = [
      { segment: 0, score: 0.1, t_start: 20.2, t_end: 20.6 },
      { segment: 1, score: 0.1, t_start: 20.6, t_end: 21.4 },
      { segment: 2, score: 1, t_start: 21.4, t_end: 22 },
    ];
    expect(timelineLabels(dup)).toEqual(["00:20", "", "00:21 ▲"]);
  });

  it("the Incident Detail page uses them, and the PEAK heading too", async () => {
    const inc = makeIncident({ duration_s: 4, timeline: segs(16, 4, 5) });
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": inc });
    renderAt("/incidents/59");
    const row = await screen.findByTestId("timeline-labels");
    const shown = Array.from(row.children).map((c) => c.textContent).filter(Boolean);
    expect(new Set(shown).size).toBe(shown.length);
    expect(screen.getByText("PEAK 1.3 s–1.5 s")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Segment 1.3 s to 1.5 s, score 1.00, peak" })).toBeInTheDocument();
  });
});

// ------------------------------------------------------------------------------------------ items 1, 2, 3, 6
describe("incident player (items 1, 2, 3, 6)", () => {
  const open = async (over = {}) => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": makeIncident(over) });
    renderAt("/incidents/59");
    return screen.findByLabelText("Stored video Robbery102_x264.mp4");
  };

  it("ANALYSED overlay sits at the top, clear of the native control bar (item 1)", async () => {
    await open();
    const o = screen.getByTestId("analysed-overlay");
    expect(o).toHaveTextContent(/^ANALYSED .* · ACCURATE/);
    expect(o.className).toMatch(/\btop-/);
    expect(o.className).not.toMatch(/\bbottom-/);
  });

  it("player box spans the panel; the video fills it and is centred (item 2)", async () => {
    const video = await open();
    const box = screen.getByTestId("player-box");
    expect(box.className).toContain("w-full");
    expect(box.className).not.toMatch(/aspect-/);          // aspect ratio + max-height shrank the width
    expect(box.className).toContain("justify-center");
    expect(video.className).toContain("w-full");
    expect(video.className).toContain("object-contain");
  });

  it("print shows the peak snapshot instead of the video box; report keeps no duplicate thumbnail (item 3)", async () => {
    await open();
    expect(screen.getByTestId("player-box").className).toContain("print:hidden");
    const p = screen.getByTestId("print-snapshot");
    expect(p.className).toMatch(/\bhidden\b/);
    expect(p.className).toContain("print:block");
    expect(within(p).getByAltText("Peak frame of SRC-0059 (print)")).toHaveAttribute(
      "src",
      "http://127.0.0.1:5000/history/59/snapshot",
    );
    expect(p).toHaveTextContent("Peak frame · 00:42");
    expect(screen.getByAltText("Peak frame of SRC-0059").parentElement!.className).toContain("print:hidden");
    // report, top-3, timeline and facts stay printable
    for (const el of [screen.getByRole("article", { name: "Report" }), screen.getByTestId("timeline")])
      expect(el.className).not.toContain("print:hidden");
  });

  it("print without a snapshot says so", async () => {
    await open({ snapshot_url: null });
    expect(screen.getByTestId("print-snapshot")).toHaveTextContent("No snapshot stored for this incident.");
  });

  it("a codec the browser can't play (error event): message + snapshot, no seek (item 6)", async () => {
    const video = await open();
    fireEvent.error(video);
    const box = await screen.findByTestId("unplayable");
    expect(within(box).getByRole("status")).toHaveTextContent(UNPLAYABLE_TEXT);
    expect(within(box).getByAltText("Peak frame of SRC-0059 (video can't play)")).toBeInTheDocument();
    expect(screen.queryByLabelText("Stored video Robbery102_x264.mp4")).not.toBeInTheDocument();
    expect(screen.queryByTestId("playback")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Jump to peak/ })).not.toBeInTheDocument();
    for (const b of within(screen.getByTestId("timeline")).getAllByRole("button")) expect(b).toBeDisabled();
    expect(screen.getByTestId("timeline").parentElement).not.toHaveTextContent("Click a bar");
  });

  it("metadata loads but no picture (videoWidth 0, e.g. HEVC): same message (item 6)", async () => {
    const video = await open();
    fireEvent.loadedMetadata(video);                       // jsdom: videoWidth is 0
    expect(await screen.findByText(UNPLAYABLE_TEXT)).toBeInTheDocument();
  });

  it("videoPlayable rules", () => {
    expect(videoPlayable({ type: "error" })).toBe(false);
    expect(videoPlayable({ type: "loadedmetadata", videoWidth: 0 })).toBe(false);
    expect(videoPlayable({ type: "loadedmetadata", videoWidth: 320 })).toBe(true);
  });
});

// ------------------------------------------------------------------------------------------ item 5
describe("ops dashboard text values (item 5)", () => {
  it("numbers big, words small", async () => {
    expect(isNumericValue("14.7 s")).toBe(true);
    expect(isNumericValue("32")).toBe(true);
    expect(isNumericValue("—")).toBe(true);
    expect(isNumericValue("no warm run yet")).toBe(false);

    mockFetch({ "/api/v3/status": makeStatus(), "/api/v3/timing": makeTiming(), "/history": [], "/api/v3/jobs": [] });
    renderAt("/ops");
    const acc = await screen.findByTestId("kpi-accurate-value");
    expect(acc).toHaveTextContent("no warm run yet");
    expect(acc.className).not.toContain("text-[26px]");
    await waitFor(() => expect(screen.getByTestId("kpi-fast-value").className).toContain("text-[26px]"));
  });
});

// ------------------------------------------------------------------------------------------ cleanup + about
describe("cleanup and the About page", () => {
  it.each(["/classic/dashboard", "/classic/history", "/classic/analytics", "/classic/settings"])(
    "%s is gone (console not-found page)",
    async (path) => {
      mockFetch({ "/api/v3/status": makeStatus() });
      renderAt(path);
      expect(await screen.findByRole("heading", { level: 1, name: "Page not found" })).toBeInTheDocument();
    },
  );

  it("old source files are removed", () => {
    const exists = (f: string) => existsSync(resolve(process.cwd(), f.slice(1)));
    for (const gone of [
      "/src/pages/Dashboard.tsx",
      "/src/pages/History.tsx",
      "/src/pages/Analytics.tsx",
      "/src/pages/Settings.tsx",
      "/src/pages/Index.tsx",
      "/src/api/predictionApi.ts",
      "/src/hooks/usePrediction.ts",
      "/src/hooks/useWebcam.ts",
      "/src/components/landing",
      "/src/components/layout",
      "/src/components/dashboard",
    ])
      expect(exists(gone), gone).toBe(false);
    expect(exists("/src/pages/console/About.tsx")).toBe(true);
  });

  it("/about is a console page with measured numbers and no ResNet50 / V2 texts", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    const { container } = renderAt("/about");
    expect(await screen.findByRole("heading", { level: 1, name: "About VioDetect" })).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Main" })).toBeInTheDocument();
    const text = container.textContent ?? "";
    expect(text).not.toMatch(/ResNet|\bV2\b|Model V2|single-frame|real-time/i);
    const table = screen.getByRole("table", { name: "Measured numbers for fast and accurate mode" });
    expect(within(table).getAllByRole("row")).toHaveLength(MEASURED.length + 1);
    for (const v of ["12.9 s (10.4–18.8)", "94.2 s (67.8–95.8)", "0.707", "0.753", "10.0% (15 / 150)", "6.7% (10 / 150)"])
      expect(table).toHaveTextContent(v);
    expect(within(screen.getByRole("list", { name: "Crime classes" })).getAllByRole("listitem")).toHaveLength(13);
    expect(CRIME_CLASSES).not.toContain("NormalVideos");
  });
});

// ------------------------------------------------------------------------------------------ accessibility
describe("accessibility pass", () => {
  it("load errors are announced (role=alert); no text colour below 4.5:1 (#5C6E7E) is left", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history": () => Promise.reject(new TypeError("offline")) });
    renderAt("/log");
    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load the Incident Log from the backend.");
    const { readFileSync, readdirSync } = await import("node:fs");
    const dir = resolve(process.cwd(), "src/pages/console");
    for (const f of readdirSync(dir)) expect(readFileSync(resolve(dir, f), "utf8"), f).not.toContain("#5C6E7E");
  });

  const PAGES = ["/", "/analyze", "/incidents/59", "/log", "/ops", "/alerts", "/live", "/about"];

  it.each(PAGES)("%s: one h1, skip link to main, images have alt text, buttons have names", async (path) => {
    mockFetch({
      "/api/v3/status": makeStatus(),
      "/api/v3/timing": makeTiming(),
      "/api/v3/jobs": [],
      "/history/59": makeIncident(),
      "/history": [makeIncident()],
      "/settings": {
        email_enabled: false,
        telegram_enabled: true,
        browser_enabled: false,
        confidence_threshold: 0.6,
        email_receiver: "",
        telegram_chat_id: "1",
      },
    });
    const { container } = renderAt(path);
    await screen.findAllByRole("heading", { level: 1 });
    await waitFor(() => expect(screen.queryByText("Loading…")).not.toBeInTheDocument());
    expect(screen.getAllByRole("heading", { level: 1 })).toHaveLength(1);
    expect(screen.getByRole("link", { name: "Skip to content" })).toHaveAttribute("href", "#console-main");
    expect(container.querySelector("main#console-main")).not.toBeNull();
    for (const img of Array.from(container.querySelectorAll("img"))) expect(img.getAttribute("alt")).toBeTruthy();
    for (const b of screen.queryAllByRole("button")) expect(b).toHaveAccessibleName();
  });
});
