import { useState, useCallback } from "react";
import { useToast } from "@/hooks/use-toast";
import { predictionApi } from "@/api/predictionApi";
import { PredictionResult } from "@/types";

export function usePrediction() {
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const { toast } = useToast();

  const clearResult = useCallback(() => {
    setResult(null);
    setFileName(null);
  }, []);

  const analyzeVideo = useCallback(async (file: File) => {
    if (!file) return;

    // Reset previous execution results
    setResult(null);
    setFileName(file.name);
    setIsAnalyzing(true);

    try {
      const data = await predictionApi.uploadVideo(file);
      setResult(data);

      toast({
        title: "Analysis Complete",
        description: `Detection: ${data["Primary Prediction"]} - ${data["Detected Category"]} (${Math.round(
          data["Confidence Score"] * 100
        )}%)`,
        variant: data["Primary Prediction"] === "Violent" ? "destructive" : "default",
      });

      // Browser notification checks based on LocalStorage / API config
      let settingsObj = null;
      const savedSettings = localStorage.getItem("viodetect_settings");
      console.log("[DEBUG NOTIFICATION] Saved Settings from LocalStorage:", savedSettings);
      
      if (savedSettings) {
        try {
          settingsObj = JSON.parse(savedSettings);
        } catch (e) {
          console.error("[DEBUG NOTIFICATION] Error parsing local storage settings:", e);
        }
      }

      if (!settingsObj) {
        try {
          console.log("[DEBUG NOTIFICATION] Local storage settings empty. Fetching from backend API...");
          settingsObj = await predictionApi.getSettings();
          localStorage.setItem("viodetect_settings", JSON.stringify(settingsObj));
        } catch (e) {
          console.error("[DEBUG NOTIFICATION] Failed to fetch settings from backend:", e);
        }
      }

      if (settingsObj) {
        try {
          const hasVio = data["Primary Prediction"] === "Violent";
          const confScore = data["Confidence Score"];
          const threshold = settingsObj.confidence_threshold;
          const isEnabled = settingsObj.browser_enabled;

          console.log("[DEBUG NOTIFICATION] Browser Check - Enabled:", isEnabled, "Primary:", data["Primary Prediction"], "Confidence:", confScore, "Threshold:", threshold);

          if (
            isEnabled &&
            hasVio &&
            confScore >= threshold
          ) {
            console.log("[DEBUG NOTIFICATION] Triggering browser desktop notification...");
            if ("Notification" in window) {
              console.log("[DEBUG NOTIFICATION] Notification API supported. Permission state:", Notification.permission);
              if (Notification.permission === "granted") {
                new Notification("Violence Detected", {
                  body: `Incident: ${data["Detected Category"]} (${Math.round(
                    confScore * 100
                  )}%)\nFile: ${file.name}`,
                });
                console.log("[DEBUG NOTIFICATION] Browser Notification Fired successfully!");
              } else {
                console.warn("[DEBUG NOTIFICATION] Notification permission is not granted.");
              }
            } else {
              console.warn("[DEBUG NOTIFICATION] Notification API not supported in window.");
            }
          } else {
            console.log("[DEBUG NOTIFICATION] Conditions not met. Notification skipped.");
          }
        } catch (e) {
          console.error("[DEBUG NOTIFICATION] Error processing browser notification checks:", e);
        }
      }
    } catch (error) {
      console.error("Error analyzing video:", error);
      toast({
        title: "Error",
        description: "Failed to analyze video. Please make sure the backend is running.",
        variant: "destructive",
      });
    } finally {
      setIsRunning(false);
    }
  }, [toast]);

  // Support both isRunning and isAnalyzing for backwards compatibility
  const isRunning = isAnalyzing;
  const setIsRunning = setIsAnalyzing;

  return {
    isAnalyzing,
    isRunning,
    result,
    fileName,
    analyzeVideo,
    clearResult,
    setResult,
  };
}
