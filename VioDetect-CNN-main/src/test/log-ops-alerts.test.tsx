import { afterEach, describe, expect, it, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AppRoutes } from "@/routes";
import { timingTiles } from "@/pages/console/OperationsDashboard";
import { legacyIncident, makeIncident, makeStatus, makeTiming, mockFetch } from "./fixtures";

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

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const many = [
  makeIncident({ id: 60, filename: "videoplayback_7.mp4", decision_tier: "uncertain", detected_category: "Shooting", top3: [{ class: "Shooting", p: 0.38 }] }),
  makeIncident({ id: 59 }),
  ...Array.from({ length: 30 }, (_, i) => legacyIncident(50 - i)),
];

const SETTINGS = {
  email_enabled: true,
  telegram_enabled: true,
  browser_enabled: true,
  confidence_threshold: 0.6,
  email_receiver: "someone@example.org",
  telegram_chat_id: "123",
};

describe("Incident Log", () => {
  it("table with LEGACY tag, uncertain wording, paging and filters; a row opens the incident", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/history/60": many[0], "/history": many, "/api/v3/jobs": [] });
    renderAt("/log");
    expect(await screen.findByText(/32 RECORDS · 2 v3 · 30 LEGACY · TIMES IN/)).toBeInTheDocument();
    expect(screen.getAllByTestId("log-row")).toHaveLength(25);
    expect(screen.getByTestId("log-count")).toHaveTextContent("Showing 1–25 of 32");
    const first = screen.getAllByTestId("log-row")[0];
    expect(first).toHaveTextContent("Uncertain · most likely Shooting (38%)");
    expect(within(first).getAllByText("—").length).toBeGreaterThan(0); // no bare percentage for uncertain
    expect(screen.getAllByText("LEGACY").length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole("button", { name: "Next ›" }));
    expect(screen.getAllByTestId("log-row")).toHaveLength(7);

    fireEvent.change(screen.getByLabelText("MODE"), { target: { value: "accurate" } });
    expect(screen.getAllByTestId("log-row")).toHaveLength(2);
    expect(screen.getByTestId("log-count")).toHaveTextContent("Showing 1–2 of 2 matching");
    fireEvent.change(screen.getByLabelText("SEARCH"), { target: { value: "nothing-like-this" } });
    expect(screen.getByText("No incidents match these filters.")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getAllByTestId("log-row")).toHaveLength(25);

    fireEvent.click(screen.getAllByTestId("log-row")[0]);
    expect(await screen.findByRole("heading", { level: 1, name: /^Incident SRC-0060/ })).toBeInTheDocument();
  });
});

describe("Operations Dashboard", () => {
  it("KPIs and charts are counted from the records, times from /api/v3/timing", async () => {
    mockFetch({ "/api/v3/status": makeStatus(), "/api/v3/timing": makeTiming(), "/history": many, "/api/v3/jobs": [] });
    renderAt("/ops");
    expect(await screen.findByTestId("kpi-records")).toHaveTextContent("32");
    expect(screen.getByTestId("kpi-records")).toHaveTextContent("2 v3 · 30 legacy CNN");
    expect(screen.getByTestId("kpi-critical")).toHaveTextContent("2");
    await waitFor(() => expect(screen.getByTestId("kpi-fast")).toHaveTextContent("14.7 s"));
    expect(screen.getByTestId("kpi-fast")).toHaveTextContent("median of 3 runs (11.3 s–15.8 s)");
    expect(screen.getByTestId("kpi-fast")).toHaveTextContent("1 before the warm-up fix: 47.8 s, not in the median");
    expect(screen.getByTestId("kpi-accurate")).toHaveTextContent("no warm run yet");
    expect(screen.getByRole("region", { name: "SEVERITY · ALL 32 RECORDS" })).toHaveTextContent("CRITICAL");
    expect(screen.getAllByText("Table view").length).toBe(5);
  });

  it("timing tiles with warm and cold accurate runs", () => {
    const t = makeTiming();
    t.accurate = { warm: { n: 1, median_s: 89.099, min_s: 89.099, max_s: 89.099 }, cold: { n: 1, median_s: 197.563, min_s: 197.563, max_s: 197.563 }, unknown: { n: 0 } };
    expect(timingTiles(t).accurate).toEqual({ value: "89.1 s", note: "median of 1 run (89.1 s–89.1 s) · 1 incl. model load: 198 s, not in the median" });
  });
});

describe("Alert Configuration", () => {
  it("channels as yes/no, no secrets; slider, cooldown, rules; save posts the form", async () => {
    const posted: unknown[] = [];
    mockFetch({
      "/api/v3/status": makeStatus(),
      "/history": [],
      "/settings": (_u: string, init?: RequestInit) => {
        if (init?.method === "POST") {
          posted.push(JSON.parse(String(init.body)));
          return { message: "ok" };
        }
        return SETTINGS;
      },
    });
    renderAt("/alerts");
    const tg = await screen.findByTestId("row-telegram");
    await waitFor(() => expect(tg).toHaveTextContent("YES"));
    expect(screen.getByTestId("row-email")).toHaveTextContent("NO · set SMTP_USERNAME / SMTP_PASSWORD");
    expect(await screen.findByTestId("slider-value")).toHaveTextContent("60%");
    expect(screen.getByText("60 s")).toBeInTheDocument();
    const rules = screen.getByTestId("rules");
    expect(rules).toHaveTextContent("Every CRITICAL video sends an alert");
    expect(rules).toHaveTextContent("p ≥ 0.71");
    expect(document.body.textContent).not.toMatch(/000:FAKE|not-a-real-password/);

    expect(screen.getByRole("button", { name: "Saved" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Accurate-mode confidence threshold"), { target: { value: "75" } });
    fireEvent.click(screen.getByLabelText("Email enabled"));
    fireEvent.click(screen.getByRole("button", { name: "Save configuration" }));
    await waitFor(() => expect(posted).toHaveLength(1));
    expect(posted[0]).toEqual({ ...SETTINGS, confidence_threshold: 0.75, email_enabled: false });
  });
});

describe("browser notifications", () => {
  it("announce only new CRITICAL v3 incidents, when allowed and enabled", async () => {
    const shown: string[] = [];
    class FakeNotification {
      static permission = "granted";
      onclick: (() => void) | null = null;
      constructor(title: string) {
        shown.push(title);
      }
    }
    vi.stubGlobal("Notification", FakeNotification);
    let rows = [makeIncident({ id: 59 })];
    mockFetch({ "/api/v3/status": makeStatus(), "/history": () => rows, "/api/v3/jobs": [] });
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <QueryClientProvider client={qc}>
        <MemoryRouter initialEntries={["/live"]}>
          <AppRoutes />
        </MemoryRouter>
      </QueryClientProvider>,
    );
    await waitFor(() => expect(qc.getQueryData(["incidents"])).toBeTruthy());
    expect(shown).toEqual([]); // existing incidents are not announced
    rows = [
      makeIncident({ id: 61, mode: "fast", decision_tier: "top3_only" }),
      makeIncident({ id: 60, severity: "CLEAR", primary_prediction: "Non-Violent", detected_category: "NormalVideos" }),
      makeIncident({ id: 59 }),
    ];
    await act(() => qc.refetchQueries({ queryKey: ["incidents"] }));
    await waitFor(() => expect(shown).toEqual(["VioDetect: Suspicious activity"]));
  });
});
