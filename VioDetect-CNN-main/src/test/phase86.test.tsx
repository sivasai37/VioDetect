// Phase 8.6: chips status bar, spacing, dark/light theme, and fixes 1–5 from the 8.5 browser check.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes } from "@/routes";
import { THEME_KEY } from "@/context/ThemeContext";
import { factGroups, timelineBarColor } from "@/pages/console/IncidentDetail";
import { tileLabel } from "@/pages/console/MonitoringWall";
import { alertSummary, gpuCardText } from "@/lib/console";
import { makeIncident, makeStatus, mockFetch } from "./fixtures";

const SRC = resolve(process.cwd(), "src");
const css = readFileSync(resolve(SRC, "index.css"), "utf8");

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

beforeEach(() => {
  localStorage.clear();
  document.documentElement.className = "";
});
afterEach(() => vi.unstubAllGlobals());

/** --cc-* tokens of one CSS block, by its selector. */
function tokens(selector: string, from = css): Record<string, string> {
  const i = from.indexOf(`${selector} {`);
  const block = from.slice(i, from.indexOf("}", i));
  return Object.fromEntries([...block.matchAll(/--cc-([a-z0-9]+):\s*(#[0-9A-Fa-f]{6})/g)].map((m) => [m[1], m[2]]));
}

function contrast(a: string, b: string) {
  const lum = (h: string) => {
    const c = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255).map((x) => (x <= 0.03928 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4));
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  };
  const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p);
  return (x + 0.05) / (y + 0.05);
}

// ------------------------------------------------------------------------------------------ theme
describe("dark / light theme", () => {
  it("default dark; the sun/moon button switches, and the choice is remembered", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    const first = renderAt("/live");
    const btn = await screen.findByRole("button", { name: "Switch to light theme" });
    expect(document.documentElement).toHaveClass("dark");
    fireEvent.click(btn);
    expect(document.documentElement).toHaveClass("light");
    expect(document.documentElement).not.toHaveClass("dark");
    expect(localStorage.getItem(THEME_KEY)).toBe("light");
    expect(screen.getByRole("button", { name: "Switch to dark theme" })).toBeInTheDocument();
    first.unmount();
    renderAt("/live");                                                 // a new visit reads the saved choice
    expect(await screen.findByRole("button", { name: "Switch to dark theme" })).toBeInTheDocument();
    expect(document.documentElement).toHaveClass("light");
  });

  it("storage blocked: still dark, no crash", async () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new Error("blocked");
    });
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/live");
    expect(await screen.findByRole("button", { name: "Switch to light theme" })).toBeInTheDocument();
    vi.restoreAllMocks();
  });

  it("every console colour has a dark and a light value; print always uses the light ones", () => {
    const dark = tokens(".console");
    const light = tokens("html.light .console");
    const print = tokens("html .console, html.light .console, html.dark .console", css.slice(css.indexOf("@media print")));
    expect(Object.keys(dark).length).toBeGreaterThan(30);
    expect(Object.keys(light).sort()).toEqual(Object.keys(dark).sort());
    expect(print).toEqual(light);
    const tw = readFileSync(resolve(SRC, "..", "tailwind.config.ts"), "utf8");
    for (const k of Object.keys(dark)) expect(tw).toContain(`${k}: "var(--cc-${k})"`);
  });

  it("light theme text passes WCAG AA (4.5:1) on panels, page and chips; video frame stays dark", () => {
    const L = tokens("html.light .console");
    for (const fg of ["text", "hi", "soft", "dim", "faint", "accent", "red", "amber", "green", "btntext", "dangertext", "modetag"])
      for (const bg of ["panel", "bg", "chip"]) expect(contrast(L[fg], L[bg]), `${fg} on ${bg}`).toBeGreaterThanOrEqual(4.5);
    expect(contrast(L.hi, L.alarm)).toBeGreaterThanOrEqual(4.5);
    expect(contrast(L.badgeink, L.red)).toBeGreaterThanOrEqual(4.5);
    expect(L.frame).toBe(tokens(".console").frame);                     // dark frame in both themes
    const D = tokens(".console");
    for (const fg of ["text", "soft", "dim", "faint"]) expect(contrast(D[fg], D.panel), `dark ${fg}`).toBeGreaterThanOrEqual(4.5);
  });

  it("no hard-coded theme colours and no text under 12 px in console code", () => {
    // text on the always-dark video frame / camera placeholder may use fixed light colours
    const frameOnly = new Set(["#EEF3F7", "#8FA0B0", "#F5B341", "#B8C4CF", "#7CC8F2", "#B5E1FA", "#2A3A4A", "#0C1218", "#8193A3"]);
    for (const dir of ["pages/console", "components/console"])
      for (const f of readdirSync(resolve(SRC, dir))) {
        const text = readFileSync(resolve(SRC, dir, f), "utf8");
        expect(text, f).not.toMatch(/text-\[(9|10|11)px\]/);
        for (const hex of text.match(/#[0-9A-Fa-f]{6}/g) ?? []) expect(frameOnly.has(hex.toUpperCase()), `${f}: ${hex}`).toBe(true);
      }
  });
});

// ------------------------------------------------------------------------------------------ status bar
describe("status bar: one row of chips", () => {
  it("chips with details in tooltips; System details opens, closes on Escape and on a click outside", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/live");
    expect(await screen.findByText("Online")).toBeInTheDocument();
    expect(screen.getByTestId("alerts")).toHaveTextContent("Alerts2 ✓1 ⚠");
    const btn = screen.getByRole("button", { name: /System details/ });
    expect(btn).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(btn);
    expect(screen.getByRole("region", { name: "System details" })).toHaveTextContent("GPU 1,037 / 2,048 MB");
    fireEvent.mouseDown(screen.getByRole("heading", { level: 1 }));
    expect(screen.queryByRole("region", { name: "System details" })).not.toBeInTheDocument();
  });

  it("helpers", () => {
    expect(gpuCardText({ used_mb: 1609, total_mb: 2048, models_mb: 197 })).toBe("GPU 1,609 / 2,048 MB");
    expect(alertSummary(makeStatus())).toEqual({ ok: 2, warn: 1, paused: false });
    const paused = makeStatus();
    paused.alerts.server_alerts_enabled = false;
    expect(alertSummary(paused)).toEqual({ ok: 0, warn: 0, paused: true });
  });
});

// ------------------------------------------------------------------------------------------ fixes
const clear = (over = {}) =>
  makeIncident({
    id: 70,
    filename: "Normal_Videos_003_x264.mp4",
    primary_prediction: "Non-Violent",
    detected_category: "NormalVideos",
    confidence_score: 0.71,
    decision_tier: "class",
    severity: "CLEAR",
    top3: [
      { class: "NormalVideos", p: 0.71 },
      { class: "Shooting", p: 0.06 },
      { class: "Explosion", p: 0.05 },
    ],
    details: { binary: { p_anomalous: 0.29, violent: false, threshold: 0.753 } },
    ...over,
  });

describe("fix 1: timeline of a video that is not flagged", () => {
  it("neutral bars, no red PEAK, labelled 'Highest segment (video not flagged)'", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/70": clear() });
    renderAt("/incidents/70");
    const label = await screen.findByTestId("peak-label");
    expect(label).toHaveTextContent("Highest segment (video not flagged) 00:42–00:44");
    expect(label.className).not.toContain("text-cc-red");
    expect(screen.queryByText(/^PEAK/)).not.toBeInTheDocument();
    for (const bar of screen.getAllByTestId("timeline-bar")) expect(bar.style.background).not.toMatch(/red|amber/);
  });

  it("flagged videos keep red / amber; the colour rule", async () => {
    expect(timelineBarColor(1, 1, true)).toBe("var(--cc-red)");
    expect(timelineBarColor(0.6, 1, true)).toBe("var(--cc-amber)");
    expect(timelineBarColor(1, 1, false)).toBe("var(--cc-neutral)");
    expect(timelineBarColor(0.6, 1, false)).toBe("var(--cc-barlow)");
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": makeIncident() });
    renderAt("/incidents/59");
    expect(await screen.findByTestId("peak-label")).toHaveTextContent("PEAK 00:42–00:44");
  });
});

describe("fix 2: fast mode, not flagged", () => {
  const fastClear = makeIncident({
    id: 71,
    mode: "fast",
    decision_tier: "top3_only",
    primary_prediction: "Non-Violent",
    detected_category: "NormalVideos",
    confidence_score: 0.51,
    severity: "CLEAR",
    details: null,
  });

  it("reads 'Not flagged · p = 0.49 (threshold 0.71)', never 'Not flagged 51%'", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/71": fastClear });
    renderAt("/incidents/71");
    const answer = await screen.findByTestId("answer");
    expect(answer).toHaveTextContent(/^Not flagged · p = 0\.49 \(threshold 0\.71\)$/);
    expect(answer).not.toHaveTextContent("51%");
    expect(screen.queryByTestId("flag-line")).not.toBeInTheDocument();   // the answer already says it
    expect(tileLabel(fastClear)).toBe("Not flagged · p = 0.49");
  });
});

describe("fix 3: print", () => {
  it("top-3 track uses the track colour, which is light grey on paper", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": makeIncident() });
    renderAt("/incidents/59");
    for (const t of await screen.findAllByTestId("top3-track")) expect(t.className).toContain("bg-cc-track");
    const print = tokens("html .console, html.light .console, html.dark .console", css.slice(css.indexOf("@media print")));
    expect(print.track).toBe("#E3E8EC");
  });
});

describe("fix 4: About", () => {
  it("false-alarm sentence is not a measured claim; all 13 classes incl. Vandalism", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/about");
    expect(await screen.findByText(/many alerts will be false alarms, so every alert needs an operator check/)).toBeInTheDocument();
    expect(screen.queryByText(/most alerts there will be false alarms/)).not.toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Crime classes" });
    expect(within(list).getAllByRole("listitem")).toHaveLength(13);
    expect(within(list).getByText("Vandalism")).toBeVisible();
  });
});

describe("fix 5: docs", () => {
  it("out-of-domain section says the flag p is stored in _job.json", () => {
    const doc = readFileSync(resolve(process.cwd(), "docs", "v3_phase8_frontend_plan.md"), "utf8");
    expect(doc).toContain("_job.json");
    expect(doc).not.toContain("The flag p isn't a database column: it is kept with the job result in memory");
  });
});

// ------------------------------------------------------------------------------------------ layout
describe("less congestion", () => {
  it("wall: large tiles, feed entries wrap (no truncation)", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/api/v3/jobs": [], "/history": [makeIncident(), clear()] });
    const { container } = renderAt("/");
    await screen.findAllByTestId("wall-tile");
    expect(screen.getByRole("generic", { name: "Recent incidents" }).className).toContain("minmax(300px,1fr)");
    for (const item of screen.getAllByTestId("feed-item")) expect(item.innerHTML).not.toMatch(/truncate|text-ellipsis/);
    expect(container.querySelector(".console")!.className).toContain("text-[14px]");
  });

  it("incident: report column at least 420 px; facts grouped", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/59": makeIncident({ details: { video: { duration_s: 61, fps: 30, frames: 1830 } } }) });
    renderAt("/incidents/59");
    expect((await screen.findByRole("article", { name: "Report" })).className).toContain("flex-[2_1_420px]");
    const facts = screen.getByTestId("facts");
    for (const g of ["Analysis", "Video", "Timing"]) expect(within(facts).getByRole("heading", { name: g })).toBeInTheDocument();
    expect(facts).toHaveTextContent("01:01 · 30 fps · 1,830 frames");
  });

  it("factGroups leaves out what is unknown", () => {
    const legacy = makeIncident({ mode: null, model_version: null, duration_s: null, processing_s: null, timeline: null });
    expect(factGroups(legacy).map((g) => g.title)).toEqual(["Analysis"]);
  });

  it("every console page uses the 20 px page gap and 24 px padding", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    const { container } = renderAt("/live");
    await screen.findByRole("heading", { level: 1 });
    await waitFor(() => expect(container.querySelector("main")!.className).toMatch(/\bp-6\b.*\bgap-5\b/));
  });
});
