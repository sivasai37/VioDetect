import React from "react";
import {
  Camera,
  CameraOff,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  Activity,
  Zap,
  Eye,
  AlertTriangle
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useWebcam } from "@/hooks/useWebcam";
import { LiveDetectionProps } from "@/types";

export default function LiveDetection({ onPredictionChange }: LiveDetectionProps) {
  const {
    videoRef,
    canvasRef,
    isActive,
    isInitializing,
    result,
    isProcessing,
    startCamera,
    stopCamera,
  } = useWebcam({ onPredictionChange });

  const detectedCategory = result?.["Detected Category"];
  const isViolent = result?.["Primary Prediction"] === "Violent";
  const confidence = result?.["Confidence Score"];

  return (
    <div className="w-full flex flex-col h-full">
      {/* Video Viewport Container */}
      <div className="relative aspect-video w-full rounded-2xl overflow-hidden border border-border bg-muted/30 shadow-inner flex flex-col justify-center items-center">
        {!isActive ? (
          <div className="flex flex-col items-center justify-center p-8 text-center max-w-md">
            <div className="mb-4 h-16 w-16 rounded-2xl bg-primary/10 border border-primary/20 flex items-center justify-center text-primary shadow-sm">
              <Camera className="h-8 w-8" />
            </div>
            <h3 className="text-lg font-bold text-foreground mb-1.5">
              Live Surveillance Camera Feed
            </h3>
            <p className="text-xs text-muted-foreground mb-6 leading-relaxed">
              Activate local camera hardware for continuous single-frame inference with 10-frame rolling temporal smoothing.
            </p>
            <Button
              onClick={startCamera}
              disabled={isInitializing}
              className="rounded-xl px-6 py-2.5 font-semibold text-sm shadow-md transition-all gap-2"
            >
              {isInitializing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Connecting to Sensor...</span>
                </>
              ) : (
                <>
                  <Camera className="h-4 w-4" />
                  <span>Start Live Feed</span>
                </>
              )}
            </Button>
          </div>
        ) : (
          <>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-cover"
            />
            <canvas ref={canvasRef} className="hidden" />

            {/* Live Feed Header Overlay */}
            <div className="absolute top-4 left-4 right-4 flex items-center justify-between pointer-events-none">
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-background/85 dark:bg-card/85 backdrop-blur-md border border-border shadow-sm text-xs font-semibold">
                  <span className="relative flex h-2 w-2">
                    <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-400 opacity-75"></span>
                    <span className="relative inline-flex rounded-full h-2 w-2 bg-red-500"></span>
                  </span>
                  <span className="text-foreground tracking-wide font-mono uppercase text-[11px]">REC • LIVE</span>
                </div>

                {isProcessing && (
                  <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-background/85 dark:bg-card/85 backdrop-blur border border-border text-[11px] font-medium text-muted-foreground">
                    <Loader2 className="h-3 w-3 animate-spin text-primary" />
                    <span>Inference</span>
                  </div>
                )}
              </div>

              <Button
                onClick={stopCamera}
                variant="destructive"
                size="sm"
                className="pointer-events-auto rounded-xl px-3 py-1.5 text-xs font-medium shadow-md gap-1.5"
              >
                <CameraOff className="h-3.5 w-3.5" />
                <span>Stop Feed</span>
              </Button>
            </div>

            {/* Bottom Live Analysis HUD Overlay */}
            {result && (
              <div className="absolute bottom-4 left-4 right-4 pointer-events-none">
                <div
                  className={cn(
                    "rounded-xl border backdrop-blur-xl p-4 shadow-xl transition-all duration-300",
                    isViolent
                      ? "border-red-500/40 bg-red-950/70 dark:bg-red-950/80 text-red-50"
                      : "border-emerald-500/40 bg-emerald-950/70 dark:bg-emerald-950/80 text-emerald-50"
                  )}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-3">
                      <div
                        className={cn(
                          "h-10 w-10 rounded-xl flex items-center justify-center shrink-0 shadow-sm",
                          isViolent ? "bg-red-500/20 text-red-300" : "bg-emerald-500/20 text-emerald-300"
                        )}
                      >
                        {isViolent ? (
                          <ShieldAlert className="h-5 w-5 animate-pulse" />
                        ) : (
                          <ShieldCheck className="h-5 w-5" />
                        )}
                      </div>
                      <div>
                        <div className="text-[10px] font-bold uppercase tracking-wider opacity-75">
                          Real-time Threat Status
                        </div>
                        <div className="text-base font-extrabold tracking-tight">
                          {isViolent ? "THREAT DETECTED" : "NORMAL ACTIVITY"}
                          <span className="mx-2 opacity-50">•</span>
                          <span className="font-mono text-sm underline decoration-dotted">
                            {detectedCategory}
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="text-right">
                      <div className="text-[10px] font-bold uppercase tracking-wider opacity-75">
                        Confidence
                      </div>
                      <div className="text-xl font-black font-mono">
                        {confidence != null ? `${Math.round(confidence * 100)}%` : "—"}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </div>

      {/* Technical Footnote / Sub-bar */}
      <div className="mt-3 flex items-center justify-between text-[11px] text-muted-foreground px-1">
        <div className="flex items-center gap-1.5">
          <Activity className="h-3.5 w-3.5 text-primary" />
          <span>Cadence: 1 frame/sec</span>
          <span className="opacity-40">•</span>
          <span>Smoothing: 10-frame deque</span>
        </div>
        <div className="flex items-center gap-1.5 font-medium">
          <Eye className="h-3.5 w-3.5" />
          <span>Input Shape: 224x224 RGB</span>
        </div>
      </div>
    </div>
  );
}
