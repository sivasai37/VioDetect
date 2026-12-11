import { Navigate, Route, Routes } from "react-router-dom";
import { ConsoleLayout } from "@/components/console/ConsoleLayout";
import { ConsoleNotFound } from "@/pages/console/Pages";
import { LiveCamera } from "@/pages/console/LiveCamera";
import { IncidentLog } from "@/pages/console/IncidentLog";
import { OperationsDashboard } from "@/pages/console/OperationsDashboard";
import { AlertConfiguration } from "@/pages/console/AlertConfiguration";
import { MonitoringWall } from "@/pages/console/MonitoringWall";
import { AnalyzeFootage } from "@/pages/console/AnalyzeFootage";
import { IncidentDetail } from "@/pages/console/IncidentDetail";
import { About } from "@/pages/console/About";

/** Old URL -> new console page (Phase 8.1). */
export const REDIRECTS: Record<string, string> = {
  "/dashboard": "/",
  "/history": "/log",
  "/analytics": "/ops",
  "/settings": "/alerts",
};

export function AppRoutes() {
  return (
    <Routes>
      <Route element={<ConsoleLayout />}>
        <Route path="/" element={<MonitoringWall />} />
        <Route path="/analyze" element={<AnalyzeFootage />} />
        <Route path="/incidents/:id" element={<IncidentDetail />} />
        <Route path="/log" element={<IncidentLog />} />
        <Route path="/ops" element={<OperationsDashboard />} />
        <Route path="/alerts" element={<AlertConfiguration />} />
        <Route path="/live" element={<LiveCamera />} />
        <Route path="/about" element={<About />} />
        <Route path="*" element={<ConsoleNotFound />} />
      </Route>
      {Object.entries(REDIRECTS).map(([from, to]) => (
        <Route key={from} path={from} element={<Navigate to={to} replace />} />
      ))}
    </Routes>
  );
}
