import React, { useState, useEffect } from "react";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  Camera,
  CheckCircle2,
  Clock,
  FileVideo,
  Gauge,
  History as HistoryIcon,
  Loader2,
  RefreshCw,
  Shield,
  ShieldAlert,
  ShieldCheck,
  Upload,
  Video,
  X,
  Zap
} from "lucide-react";
import { DashboardLayout } from "@/components/layout/DashboardLayout";
import LiveDetection from "@/components/dashboard/LiveDetection";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { usePrediction } from "@/hooks/usePrediction";
import { useAnalytics } from "@/hooks/useAnalytics";
import { PredictionResult } from "@/types";
import { CRIME_CATEGORIES } from "@/constants";
import { Link } from "react-router-dom";

export default function Dashboard() {
  const {
    isAnalyzing,
    result,
    fileName,
    analyzeVideo,
    clearResult,
  } = usePrediction();

  const { analyticsData, fetchAnalytics } = useAnalytics();
  const [activeTab, setActiveTab] = useState<"all" | "upload" | "webcam">("all");
  const [isDragOver, setIsDragOver] = useState(false);
  const [liveResult, setLiveResult] = useState<PredictionResult | null>(null);

  useEffect(() => {
    void fetchAnalytics();
  }, [fetchAnalytics]);

  const handleFileInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      void analyzeVideo(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void analyzeVideo(file);
    }
  };

  const isViolent = result?.["Primary Prediction"] === "Violent";
  const confidence = result?.["Confidence Score"];
  const category = result?.["Detected Category"];

  return (
    <DashboardLayout
      title="Surveillance Monitoring Dashboard"
      description="Real-time automated violence detection powered by V2 ResNet50 deep learning model."
      action={
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => fetchAnalytics()}
            className="rounded-xl text-xs gap-1.5 h-8 border-border bg-card hover:bg-muted"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Sync Stats</span>
          </Button>
        </div>
      }
    >
      <div className="space-y-6 max-w-7xl mx-auto">
        {/* KPI Summary Cards */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 md:gap-4">
          {/* Total Detections */}
          <div className="p-4 md:p-5 rounded-2xl border border-border bg-card shadow-sm hover:shadow-md transition-shadow">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Total Audited
              </span>
              <div className="h-8 w-8 rounded-xl bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                <FileVideo className="h-4 w-4" />
              </div>
            </div>
            <div className="text-2xl md:text-3xl font-extrabold tracking-tight text-foreground">
              {analyticsData?.totalVideos ?? "—"}
            </div>
            <div className="text-[11px] text-muted-foreground mt-1 flex items-center gap-1">
              <Clock className="h-3 w-3 text-primary" />
              <span>{analyticsData?.todayDetections ?? 0} analyzed today</span>
            </div>
          </div>

          {/* Violent Detections */}
          <div className="p-4 md:p-5 rounded-2xl border border-border bg-card shadow-sm hover:shadow-md transition-shadow">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Violent Incidents
              </span>
              <div className="h-8 w-8 rounded-xl bg-red-500/10 border border-red-500/20 flex items-center justify-center text-red-500">
                <ShieldAlert className="h-4 w-4" />
              </div>
            </div>
            <div className="text-2xl md:text-3xl font-extrabold tracking-tight text-red-500">
              {analyticsData?.violentVideos ?? "—"}
            </div>
            <div className="text-[11px] text-muted-foreground mt-1">
              <span>
                {analyticsData?.totalVideos
                  ? `${Math.round((analyticsData.violentVideos / analyticsData.totalVideos) * 100)}% of total volume`
                  : "0%"}
              </span>
            </div>
          </div>

          {/* Non-Violent Detections */}
          <div className="p-4 md:p-5 rounded-2xl border border-border bg-card shadow-sm hover:shadow-md transition-shadow">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Normal Activity
              </span>
              <div className="h-8 w-8 rounded-xl bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-500">
                <ShieldCheck className="h-4 w-4" />
              </div>
            </div>
            <div className="text-2xl md:text-3xl font-extrabold tracking-tight text-emerald-500">
              {analyticsData?.nonViolentVideos ?? "—"}
            </div>
            <div className="text-[11px] text-muted-foreground mt-1">
              <span>
                {analyticsData?.totalVideos
                  ? `${Math.round((analyticsData.nonViolentVideos / analyticsData.totalVideos) * 100)}% safe footage`
                  : "0%"}
              </span>
            </div>
          </div>

          {/* Average Model Confidence */}
          <div className="p-4 md:p-5 rounded-2xl border border-border bg-card shadow-sm hover:shadow-md transition-shadow">
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
                Model Confidence
              </span>
              <div className="h-8 w-8 rounded-xl bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-500">
                <Gauge className="h-4 w-4" />
              </div>
            </div>
            <div className="text-2xl md:text-3xl font-extrabold tracking-tight text-foreground">
              {analyticsData?.averageConfidence != null ? `${analyticsData.averageConfidence}%` : "—"}
            </div>
            <div className="text-[11px] text-muted-foreground mt-1 flex items-center gap-1">
              <BrainCircuit className="h-3 w-3 text-sky-500" />
              <span>ResNet50 Top-3 Pooling</span>
            </div>
          </div>
        </div>

        {/* View Toggle Tabs */}
        <div className="flex items-center justify-between border-b border-border pb-3">
          <div className="flex items-center gap-1.5 p-1 rounded-xl bg-muted/60 border border-border">
            <button
              onClick={() => setActiveTab("all")}
              className={cn(
                "px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all",
                activeTab === "all"
                  ? "bg-card text-foreground shadow-sm font-semibold"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              Split Surveillance View
            </button>
            <button
              onClick={() => setActiveTab("upload")}
              className={cn(
                "px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all gap-1.5 inline-flex items-center",
                activeTab === "upload"
                  ? "bg-card text-foreground shadow-sm font-semibold"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              <Video className="h-3.5 w-3.5" />
              <span>Video File Upload</span>
            </button>
            <button
              onClick={() => setActiveTab("webcam")}
              className={cn(
                "px-3.5 py-1.5 rounded-lg text-xs font-medium transition-all gap-1.5 inline-flex items-center",
                activeTab === "webcam"
                  ? "bg-card text-foreground shadow-sm font-semibold"
                  : "text-muted-foreground hover:text-foreground"
              )}
            >
              <Camera className="h-3.5 w-3.5" />
              <span>Live Camera Stream</span>
            </button>
          </div>

          <div className="hidden sm:flex items-center gap-2 text-xs text-muted-foreground">
            <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse-soft" />
            <span>Ready for Analysis</span>
          </div>
        </div>

        {/* Main Operational Split Grid */}
        <div className="grid gap-6 lg:grid-cols-2">
          {/* Panel 1: Video File Upload & Detection */}
          {(activeTab === "all" || activeTab === "upload") && (
            <div className="flex flex-col rounded-2xl border border-border bg-card p-5 md:p-6 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2.5">
                  <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                    <Video className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-sm font-bold text-foreground">
                      Recorded Footage Analysis
                    </h2>
                    <p className="text-[11px] text-muted-foreground">
                      Extracts 30 frames with Top-3 probability aggregation
                    </p>
                  </div>
                </div>

                {result && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={clearResult}
                    className="h-7 text-xs text-muted-foreground hover:text-foreground"
                  >
                    Clear Result
                  </Button>
                )}
              </div>

              {/* Drag and Drop Box */}
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={handleDrop}
                className={cn(
                  "relative rounded-xl border-2 border-dashed p-6 text-center transition-all cursor-pointer flex flex-col items-center justify-center min-h-[170px]",
                  isDragOver
                    ? "border-primary bg-primary/5"
                    : "border-border hover:border-primary/50 hover:bg-muted/40",
                  isAnalyzing && "pointer-events-none opacity-60"
                )}
              >
                <input
                  type="file"
                  accept="video/mp4,video/avi,video/mov,video/mkv"
                  onChange={handleFileInput}
                  disabled={isAnalyzing}
                  className="absolute inset-0 opacity-0 cursor-pointer w-full h-full"
                />

                {isAnalyzing ? (
                  <div className="flex flex-col items-center gap-2 py-4">
                    <Loader2 className="h-8 w-8 animate-spin text-primary" />
                    <span className="text-xs font-semibold text-foreground">
                      Ingesting & Preprocessing Video...
                    </span>
                    <span className="text-[11px] text-muted-foreground">
                      Sampling 30 uniform frames • ResNet50 inference • Top-3 aggregation
                    </span>
                  </div>
                ) : (
                  <>
                    <div className="h-10 w-10 rounded-full bg-primary/10 flex items-center justify-center text-primary mb-2.5">
                      <Upload className="h-5 w-5" />
                    </div>
                    <p className="text-xs font-semibold text-foreground">
                      Drag & Drop video file here, or <span className="text-primary underline">browse</span>
                    </p>
                    <p className="text-[11px] text-muted-foreground mt-1">
                      Supports MP4, AVI, MOV, MKV (Up to 100MB)
                    </p>
                  </>
                )}
              </div>

              {/* Upload Result Card */}
              {result && (
                <div
                  className={cn(
                    "mt-4 rounded-xl border p-4 transition-all duration-300",
                    isViolent
                      ? "border-red-500/30 bg-red-500/5 dark:bg-red-950/20"
                      : "border-emerald-500/30 bg-emerald-500/5 dark:bg-emerald-950/20"
                  )}
                >
                  <div className="flex items-center justify-between mb-3">
                    <div className="flex items-center gap-3">
                      <div
                        className={cn(
                          "h-10 w-10 rounded-xl flex items-center justify-center",
                          isViolent ? "bg-red-500/15 text-red-500" : "bg-emerald-500/15 text-emerald-500"
                        )}
                      >
                        {isViolent ? (
                          <ShieldAlert className="h-5 w-5" />
                        ) : (
                          <ShieldCheck className="h-5 w-5" />
                        )}
                      </div>
                      <div>
                        <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
                          Primary Assessment
                        </div>
                        <div
                          className={cn(
                            "text-base font-extrabold tracking-tight",
                            isViolent ? "text-red-500" : "text-emerald-500"
                          )}
                        >
                          {result["Primary Prediction"]}
                        </div>
                      </div>
                    </div>

                    <div className="text-right">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground">
                        Confidence
                      </div>
                      <div className="text-xl font-black text-foreground font-mono">
                        {confidence != null ? `${Math.round(confidence * 100)}%` : "—"}
                      </div>
                    </div>
                  </div>

                  <div className="pt-3 border-t border-border/60 flex items-center justify-between text-xs">
                    <div>
                      <span className="text-muted-foreground">Category: </span>
                      <span className="font-semibold text-foreground px-2 py-0.5 rounded bg-muted">
                        {category}
                      </span>
                    </div>
                    {fileName && (
                      <span className="text-[11px] text-muted-foreground truncate max-w-[180px]" title={fileName}>
                        {fileName}
                      </span>
                    )}
                  </div>
                </div>
              )}

              {/* Supported Classes Reference Chips */}
              <div className="mt-5 pt-4 border-t border-border">
                <span className="text-[10px] font-bold uppercase tracking-wider text-muted-foreground block mb-2">
                  14 Trained Classes Supported
                </span>
                <div className="flex flex-wrap gap-1">
                  {CRIME_CATEGORIES.map((cat) => (
                    <span
                      key={cat}
                      className="text-[10px] px-2 py-0.5 rounded-md bg-muted/60 text-muted-foreground border border-border/50"
                    >
                      {cat}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* Panel 2: Live Webcam Surveillance */}
          {(activeTab === "all" || activeTab === "webcam") && (
            <div className="flex flex-col rounded-2xl border border-border bg-card p-5 md:p-6 shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2.5">
                  <div className="h-8 w-8 rounded-lg bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-500">
                    <Camera className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 className="text-sm font-bold text-foreground">
                      Live Webcam Feed
                    </h2>
                    <p className="text-[11px] text-muted-foreground">
                      Real-time streaming with 10-frame rolling temporal smoothing
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <span className="h-2 w-2 rounded-full bg-emerald-500" />
                  <span>Camera Ready</span>
                </div>
              </div>

              <LiveDetection onPredictionChange={(res) => setLiveResult(res)} />
            </div>
          )}
        </div>

        {/* Recent Detections Quick Log Table */}
        <div className="rounded-2xl border border-border bg-card p-5 md:p-6 shadow-sm">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2.5">
              <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                <HistoryIcon className="h-4 w-4" />
              </div>
              <div>
                <h3 className="text-sm font-bold text-foreground">
                  Recent Detections Feed
                </h3>
                <p className="text-[11px] text-muted-foreground">
                  Latest activity logged into SQLite database
                </p>
              </div>
            </div>

            <Link
              to="/classic/history"
              className="text-xs font-semibold text-primary hover:underline flex items-center gap-1"
            >
              <span>View All ({analyticsData?.totalVideos ?? 0})</span>
            </Link>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-border bg-muted/40 text-muted-foreground font-semibold uppercase text-[10px] tracking-wider">
                  <th className="px-4 py-2.5">ID</th>
                  <th className="px-4 py-2.5">Source</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Category</th>
                  <th className="px-4 py-2.5">Confidence</th>
                  <th className="px-4 py-2.5">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border">
                {analyticsData?.recentDetections && analyticsData.recentDetections.length > 0 ? (
                  analyticsData.recentDetections.map((item) => {
                    const isItemViolent = item.primary_prediction === "Violent";
                    return (
                      <tr key={item.id} className="hover:bg-muted/30 transition-colors">
                        <td className="px-4 py-3 font-mono text-muted-foreground">#{item.id}</td>
                        <td className="px-4 py-3 font-medium text-foreground max-w-[200px] truncate">
                          {item.filename}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={cn(
                              "inline-flex items-center px-2 py-0.5 rounded-full text-[10px] font-semibold border",
                              isItemViolent
                                ? "bg-red-500/10 text-red-600 dark:text-red-400 border-red-500/20"
                                : "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/20"
                            )}
                          >
                            {item.primary_prediction}
                          </span>
                        </td>
                        <td className="px-4 py-3 font-medium text-foreground">
                          {item.detected_category}
                        </td>
                        <td className="px-4 py-3 font-mono font-semibold">
                          {Math.round(item.confidence_score * 100)}%
                        </td>
                        <td className="px-4 py-3 text-muted-foreground">
                          {item.timestamp}
                        </td>
                      </tr>
                    );
                  })
                ) : (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-muted-foreground">
                      No recent activity recorded yet.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
