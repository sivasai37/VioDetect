import { useCallback, useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { consoleApi } from "@/api/consoleApi";
import type { JobSummary, Mode } from "@/types/console";

/** Status bar data, polled. ``isError`` = backend unreachable (shown as OFFLINE). */
export function useSystemStatus(intervalMs = 5000) {
  return useQuery({
    queryKey: ["v3-status"],
    queryFn: consoleApi.status,
    refetchInterval: intervalMs,
    retry: false,
  });
}

export function useIncidents(intervalMs: number | false = 10000) {
  return useQuery({ queryKey: ["incidents"], queryFn: consoleApi.incidents, refetchInterval: intervalMs });
}

export function useIncident(id: number | undefined) {
  return useQuery({
    queryKey: ["incident", id],
    queryFn: () => consoleApi.incident(id as number),
    enabled: id != null && Number.isFinite(id),
  });
}

export function useTiming() {
  return useQuery({ queryKey: ["v3-timing"], queryFn: consoleApi.timing, refetchInterval: 30000 });
}

export function useRecentJobs(intervalMs = 3000) {
  return useQuery({ queryKey: ["v3-jobs"], queryFn: () => consoleApi.jobs(10), refetchInterval: intervalMs });
}

export const ACTIVE_JOB_KEY = "viodetect.activeJob";

const isActive = (j?: JobSummary) => !!j && (j.status === "queued" || j.status === "running");

/**
 * One analysis from upload to result. The job id is kept in localStorage, so a page reload resumes polling
 * the same job (the server keeps jobs across reloads; after a server restart it reports them failed).
 * ``onDone(detectionId)`` fires once when the job finishes (8.2 opens the incident page there).
 */
export function useAnalysisJob(opts: { pollMs?: number; onDone?: (detectionId: number) => void } = {}) {
  const { pollMs = 1000, onDone } = opts;
  const qc = useQueryClient();
  const [jobId, setJobId] = useState<string | null>(() => localStorage.getItem(ACTIVE_JOB_KEY));
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const q = useQuery({
    queryKey: ["v3-job", jobId],
    queryFn: () => consoleApi.job(jobId as string),
    enabled: !!jobId,
    refetchInterval: (query) => (isActive(query.state.data as JobSummary | undefined) ? pollMs : false),
    retry: false,
  });
  const job = q.data as JobSummary | undefined;

  useEffect(() => {
    if (!job || isActive(job)) return;
    localStorage.removeItem(ACTIVE_JOB_KEY);
    if (job.status === "done") {
      qc.invalidateQueries({ queryKey: ["incidents"] });
      if (job.detection_id != null) onDone?.(job.detection_id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.status, job?.id]);

  useEffect(() => {
    if (q.isError) localStorage.removeItem(ACTIVE_JOB_KEY); // unknown job id (e.g. a different database)
  }, [q.isError]);

  const submit = useCallback(async (file: File, mode: Mode) => {
    setSubmitError(null);
    setSubmitting(true);
    try {
      const r = await consoleApi.analyze(file, mode);
      localStorage.setItem(ACTIVE_JOB_KEY, r.job_id);
      setJobId(r.job_id);
    } catch (e) {
      setSubmitError(e instanceof Error ? e.message : String(e));
    } finally {
      setSubmitting(false);
    }
  }, []);

  const reset = useCallback(() => {
    localStorage.removeItem(ACTIVE_JOB_KEY);
    setJobId(null);
    setSubmitError(null);
  }, []);

  return {
    jobId,
    job,
    active: isActive(job) || submitting,
    submitting,
    error: submitError ?? (job?.status === "failed" ? job.error : null) ?? (q.isError ? "Job not found" : null),
    submit,
    reset,
  };
}
