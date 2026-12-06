import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { ACTIVE_JOB_KEY, useAnalysisJob } from "./useConsole";
import { mockFetch } from "@/test/fixtures";

function wrapper() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return ({ children }: { children: ReactNode }) => <QueryClientProvider client={qc}>{children}</QueryClientProvider>;
}

const job = (status: string, extra: object = {}) => ({
  id: "job1",
  filename: "clip.mp4",
  mode: "fast",
  status,
  stage: status === "running" ? "features" : null,
  progress: status === "done" ? 1 : 0.5,
  error: null,
  detection_id: status === "done" ? 42 : null,
  created_at: null,
  started_at: null,
  finished_at: null,
  position_in_queue: null,
  ...extra,
});

beforeEach(() => localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

describe("useAnalysisJob", () => {
  it("uploads, polls until done, then reports the detection id once", async () => {
    let polls = 0;
    const fetchMock = mockFetch({
      "/api/v3/analyze": { job_id: "job1", status: "queued", mode: "accurate", position_in_queue: 1 },
      "/api/v3/jobs/job1": () => (++polls < 3 ? job("running") : job("done")),
      "/history": [],
    });
    const onDone = vi.fn();
    const { result } = renderHook(() => useAnalysisJob({ pollMs: 10, onDone }), { wrapper: wrapper() });

    await act(() => result.current.submit(new File(["x"], "clip.mp4"), "accurate"));
    const [, init] = fetchMock.mock.calls.find(([u]) => String(u).endsWith("/api/v3/analyze"))!;
    expect((init!.body as FormData).get("mode")).toBe("accurate");
    expect(localStorage.getItem(ACTIVE_JOB_KEY)).toBe("job1");

    await waitFor(() => expect(onDone).toHaveBeenCalledWith(42));
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(result.current.job?.status).toBe("done");
    expect(localStorage.getItem(ACTIVE_JOB_KEY)).toBeNull();
  });

  it("resumes a job after a page reload", async () => {
    localStorage.setItem(ACTIVE_JOB_KEY, "job1");
    mockFetch({ "/api/v3/jobs/job1": job("running") });
    const { result } = renderHook(() => useAnalysisJob({ pollMs: 1000 }), { wrapper: wrapper() });
    await waitFor(() => expect(result.current.job?.status).toBe("running"));
    expect(result.current.active).toBe(true);
    expect(localStorage.getItem(ACTIVE_JOB_KEY)).toBe("job1");
  });

  it("surfaces upload errors from the server", async () => {
    mockFetch({
      "/api/v3/analyze": () => new Response(JSON.stringify({ error: "Unsupported file type '.txt'" }), { status: 415 }),
    });
    const { result } = renderHook(() => useAnalysisJob(), { wrapper: wrapper() });
    await act(() => result.current.submit(new File(["x"], "a.txt"), "fast"));
    expect(result.current.error).toBe("Unsupported file type '.txt'");
    expect(localStorage.getItem(ACTIVE_JOB_KEY)).toBeNull();
  });

  it("shows a failed job's error and stops resuming it", async () => {
    localStorage.setItem(ACTIVE_JOB_KEY, "job1");
    mockFetch({ "/api/v3/jobs/job1": job("failed", { error: "server restarted before the job finished" }) });
    const { result } = renderHook(() => useAnalysisJob(), { wrapper: wrapper() });
    await waitFor(() => expect(result.current.error).toBe("server restarted before the job finished"));
    expect(localStorage.getItem(ACTIVE_JOB_KEY)).toBeNull();
  });
});
