import { useRef, useState, useEffect, useCallback } from "react";
import { useToast } from "@/hooks/use-toast";
import { predictionApi } from "@/api/predictionApi";
import { PredictionResult } from "@/types";

interface UseWebcamOptions {
  onPredictionChange?: (result: PredictionResult | null) => void;
}

export function useWebcam({ onPredictionChange }: UseWebcamOptions = {}) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isActive, setIsActive] = useState(false);
  const [isInitializing, setIsInitializing] = useState(false);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const { toast } = useToast();
  const processingInterval = useRef<NodeJS.Timeout | null>(null);

  const startCamera = async () => {
    setIsInitializing(true);
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      setStream(mediaStream);
      setIsActive(true);
      toast({
        title: "Camera Started",
        description: "Live monitoring is now active.",
      });
    } catch (err) {
      console.error("Error accessing webcam:", err);
      toast({
        title: "Camera Error",
        description: "Could not access webcam. Please check permissions.",
        variant: "destructive",
      });
    } finally {
      setIsInitializing(false);
    }
  };

  const stopCamera = useCallback(() => {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      setStream(null);
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsActive(false);
    setResult(null);
    onPredictionChange?.(null);
    if (processingInterval.current) {
      clearInterval(processingInterval.current);
      processingInterval.current = null;
    }
  }, [stream, onPredictionChange]);

  useEffect(() => {
    if (isActive && stream && videoRef.current) {
      videoRef.current.srcObject = stream;
    }
  }, [isActive, stream]);

  const captureFrame = useCallback(async () => {
    if (!isActive || isProcessing || !videoRef.current || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const video = videoRef.current;
    const context = canvas.getContext("2d");

    if (context && video.readyState === video.HAVE_ENOUGH_DATA) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);

      const imageData = canvas.toDataURL("image/jpeg", 0.7);

      setIsProcessing(true);
      try {
        const data = await predictionApi.analyzeFrame(imageData);
        setResult(data);
        onPredictionChange?.(data);

        // Browser notification checks based on LocalStorage / API config
        let settingsObj = null;
        const savedSettings = localStorage.getItem("viodetect_settings");
        console.log("[DEBUG NOTIFICATION] Saved Settings from LocalStorage (Webcam):", savedSettings);
        
        if (savedSettings) {
          try {
            settingsObj = JSON.parse(savedSettings);
          } catch (e) {
            console.error("[DEBUG NOTIFICATION] Error parsing local storage settings (Webcam):", e);
          }
        }

        if (!settingsObj) {
          try {
            console.log("[DEBUG NOTIFICATION] Local storage settings empty (Webcam). Fetching from backend API...");
            settingsObj = await predictionApi.getSettings();
            localStorage.setItem("viodetect_settings", JSON.stringify(settingsObj));
          } catch (e) {
            console.error("[DEBUG NOTIFICATION] Failed to fetch settings from backend (Webcam):", e);
          }
        }

        if (settingsObj) {
          try {
            const hasVio = data["Primary Prediction"] === "Violent";
            const confScore = data["Confidence Score"];
            const threshold = settingsObj.confidence_threshold;
            const isEnabled = settingsObj.browser_enabled;

            console.log("[DEBUG NOTIFICATION] Browser Check (Webcam) - Enabled:", isEnabled, "Primary:", data["Primary Prediction"], "Confidence:", confScore, "Threshold:", threshold);

            if (
              isEnabled &&
              hasVio &&
              confScore >= threshold
            ) {
              console.log("[DEBUG NOTIFICATION] Triggering browser desktop notification (Webcam)...");
              if ("Notification" in window) {
                console.log("[DEBUG NOTIFICATION] Notification API supported. Permission state:", Notification.permission);
                if (Notification.permission === "granted") {
                  new Notification("Violence Detected", {
                    body: `Incident: ${data["Detected Category"]} (${Math.round(
                      confScore * 100
                    )}%)\nSource: Live Webcam Feed`,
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
            console.error("[DEBUG NOTIFICATION] Error processing browser notification checks (Webcam):", e);
          }
        }
      } catch (error) {
        console.error("Frame processing error:", error);
      } finally {
        setIsProcessing(false);
      }
    }
  }, [isActive, isProcessing, onPredictionChange]);

  // Handle periodic capturing interval
  useEffect(() => {
    if (isActive) {
      processingInterval.current = setInterval(captureFrame, 1000); // Process every 1 second
    } else {
      if (processingInterval.current) {
        clearInterval(processingInterval.current);
        processingInterval.current = null;
      }
    }
    return () => {
      if (processingInterval.current) {
        clearInterval(processingInterval.current);
      }
    };
  }, [isActive, captureFrame]);

  // Clean up stream on unmount
  useEffect(() => {
    return () => {
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
    };
  }, [stream]);

  return {
    videoRef,
    canvasRef,
    isActive,
    isInitializing,
    stream,
    result,
    isProcessing,
    startCamera,
    stopCamera,
  };
}
