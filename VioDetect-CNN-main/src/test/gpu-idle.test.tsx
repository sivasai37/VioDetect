// Phase 8.5 item 7 (plan A): model memory beside the card total; accurate mode's idle-unload state.
import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes } from "@/routes";
import { accurateState, gpuText } from "@/lib/console";
import { makeStatus, makeTiming, mockFetch } from "./fixtures";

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

const both = makeStatus({
  gpu: { used_mb: 2048, total_mb: 2048, models_mb: 1029 },
  modes: {
    fast: { loaded: true, binary_threshold: 0.707 },
    accurate: { loaded: true, binary_threshold: 0.753, idle_unload_min: 10, unload_in_s: 361 },
  },
});
const unloaded = makeStatus({
  gpu: { used_mb: 1609, total_mb: 2048, models_mb: 197 },
  modes: {
    fast: { loaded: true, binary_threshold: 0.707 },
    accurate: { loaded: false, binary_threshold: 0.753, idle_unload_min: 10, unloaded_at: "2026-12-08 10:00:00" },
  },
});

describe("gpuText", () => {
  it("models X MB · GPU Y / 2,048 MB", () => {
    expect(gpuText({ used_mb: 2048, total_mb: 2048, models_mb: 1029 })).toBe("models 1,029 MB · GPU 2,048 / 2,048 MB");
    expect(gpuText({ used_mb: 1037, total_mb: 2048 })).toBe("GPU 1,037 / 2,048 MB");   // older backend
    expect(gpuText(null)).toBeNull();
  });
});

describe("accurateState", () => {
  it("loaded: countdown to the idle unload, rounded up to whole minutes", () => {
    expect(accurateState(both.modes.accurate).badge).toBe("ACCURATE loaded · idle unload in 7 min");
    expect(accurateState({ loaded: true, idle_unload_min: 10, unload_in_s: 0 }).badge).toBe(
      "ACCURATE loaded · idle unload in 1 min",
    );
    expect(accurateState(both.modes.accurate).note).toBeNull();
  });

  it("unloaded for being idle: says the next run loads it first", () => {
    const a = accurateState(unloaded.modes.accurate);
    expect(a.badge).toBe("ACCURATE unloaded (idle) · next run loads it first");
    expect(a.note).toMatch(/^Unloaded after 10 min idle/);
    expect(a.title).toContain("2026-12-08 10:00:00");
  });

  it("idle unload off (0) and never loaded", () => {
    expect(accurateState({ loaded: true, idle_unload_min: 0 }).badge).toBe("ACCURATE loaded");
    expect(accurateState({ loaded: true, idle_unload_min: 0 }).title).toBe("Never unloaded (idle unload off).");
    expect(accurateState({ loaded: false }).badge).toBe("ACCURATE loads on first use");
  });
});

describe("status bar and Analyze Footage", () => {
  it("status bar shows model memory beside the card and the countdown", async () => {
    mockFetch({ "/api/v3/status": both });
    renderAt("/live");
    expect(await screen.findByTestId("gpu")).toHaveTextContent(/^GPU 2,048 \/ 2,048 MB$/);   // 8.6 chip: card only
    expect(screen.getByTestId("gpu")).toHaveAttribute("title", "models 1,029 MB · GPU 2,048 / 2,048 MB");
    expect(screen.getByTestId("accurate-badge")).toHaveTextContent("ACCURATE loaded · idle unload in 7 min");
    expect(screen.getByTestId("accurate-badge").getAttribute("title")).toContain("Unloads after 10 min");
  });

  it("after the idle unload: status bar and the accurate mode card say it loads again", async () => {
    mockFetch({ "/api/v3/status": unloaded, "/api/v3/timing": makeTiming(), "/api/v3/jobs": [] });
    renderAt("/analyze");
    expect(await screen.findByTestId("accurate-badge")).toHaveTextContent(
      "ACCURATE unloaded (idle) · next run loads it first",
    );
    expect(screen.getByTestId("gpu")).toHaveAttribute("title", "models 197 MB · GPU 1,609 / 2,048 MB");
    fireEvent.click(screen.getByRole("button", { name: /System details/ }));
    expect(screen.getByTestId("accurate-state")).toHaveTextContent("Accurate · unloaded (idle) · next run loads it first");
    expect(screen.getByRole("region", { name: "System details" })).toHaveTextContent("models 197 MB · GPU 1,609 / 2,048 MB");
    expect(await screen.findByText(/^Unloaded after 10 min idle to free GPU memory/)).toBeInTheDocument();
  });
});
