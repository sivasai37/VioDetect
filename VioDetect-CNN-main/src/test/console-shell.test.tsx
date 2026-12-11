import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes, REDIRECTS } from "@/routes";
import { NAV_ITEMS } from "@/components/console/ConsoleLayout";
import { makeStatus, mockFetch } from "./fixtures";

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

const PAGES: Array<[string, string]> = [
  ["/", "Monitoring Wall"],
  ["/analyze", "Analyze Footage"],
  ["/incidents/7", "Incident SRC-0007"],
  ["/log", "Incident Log"],
  ["/ops", "Operations Dashboard"],
  ["/alerts", "Alert Configuration"],
  ["/live", "Live Camera"],
];

describe("console shell", () => {
  it.each(PAGES)("%s has the shared status bar, the nav and its own title", async (path, title) => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt(path);
    expect(await screen.findByRole("heading", { level: 1, name: title })).toBeInTheDocument();
    const nav = screen.getByRole("navigation", { name: "Main" });
    for (const item of NAV_ITEMS) expect(within(nav).getByText(item.label)).toBeInTheDocument();
    expect(screen.getByRole("banner", { name: "System status" })).toBeInTheDocument();
  });

  it("marks the current page in the nav", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/log");
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { name: "Incident Log" })).toHaveAttribute("aria-current", "page");
    expect(within(nav).getByRole("link", { name: "Monitoring Wall" })).not.toHaveAttribute("aria-current");
  });

  it("status bar shows real status, thresholds per mode, and channels as yes/no only", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/");
    // 8.6: one row of chips; details in tooltips and the System details panel
    expect(await screen.findByText("Online")).toBeInTheDocument();
    expect(screen.getByTestId("fast-badge")).toHaveAttribute("title", "Fast loaded, flags at p ≥ 0.71");
    expect(screen.getByTestId("fast-badge")).toHaveTextContent("Fast ●loaded");
    expect(screen.getByTestId("accurate-badge")).toHaveAttribute("title", "flags at p ≥ 0.75");
    expect(screen.getByTestId("accurate-badge")).toHaveTextContent("ACCURATE loads on first use");
    expect(screen.getByTestId("gpu")).toHaveTextContent("GPU 1,037 / 2,048 MB");
    expect(screen.getByTestId("queue")).toHaveTextContent("Queue idle");
    const alerts = screen.getByTestId("alerts");
    expect(alerts).toHaveTextContent("Alerts2 ✓1 ⚠");
    expect(alerts).toHaveAttribute("title", "TELEGRAM ON · EMAIL ON · NO SMTP CREDENTIALS · BROWSER ON");
    expect(screen.queryByTestId("system-details")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /System details/ }));
    const details = screen.getByRole("region", { name: "System details" });
    expect(details).toHaveTextContent("⚠ EMAIL ON · NO SMTP CREDENTIALS");
    expect(details).toHaveTextContent("✓ TELEGRAM ON");
    expect(details).toHaveTextContent("flags at p ≥ 0.71");
    expect(screen.getByRole("button", { name: /System details/ })).toHaveAttribute("aria-expanded", "true");
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByTestId("system-details")).not.toBeInTheDocument();
  });

  it("shows Backend offline when the server is unreachable", async () => {
    mockFetch({}, true);
    renderAt("/");
    expect(await screen.findByText("Backend offline")).toBeInTheDocument();
    expect(screen.queryByTestId("models")).not.toBeInTheDocument();
  });

  it.each(Object.entries(REDIRECTS))("old URL %s redirects to %s", async (from, to) => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt(from);
    const title = PAGES.find(([p]) => p === to)![1];
    expect(await screen.findByRole("heading", { level: 1, name: title })).toBeInTheDocument();
  });

  it("live camera page (9.4): honest note; no camera before Start", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/live");
    expect(await screen.findByTestId("honest-note")).toHaveTextContent(
      "Live mode is less validated than uploads; false alarms depend strongly on the scene.",
    );
    expect(screen.getByTestId("rec")).toHaveTextContent("○ NOT RECORDING");
    expect(screen.queryByText("UPGRADING")).not.toBeInTheDocument();
  });

  it("unknown console URL shows a not-found page inside the shell", async () => {
    mockFetch({ "/api/v3/status": makeStatus() });
    renderAt("/nope");
    expect(await screen.findByRole("heading", { level: 1, name: "Page not found" })).toBeInTheDocument();
  });
});
