import { useState, useCallback } from "react";
import { useToast } from "@/hooks/use-toast";
import { predictionApi } from "@/api/predictionApi";
import { AnalyticsData } from "@/types";

export function useAnalytics() {
  const [analyticsData, setAnalyticsData] = useState<AnalyticsData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { toast } = useToast();

  const fetchAnalytics = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await predictionApi.getAnalytics();
      setAnalyticsData(data);
    } catch (err: any) {
      console.error("Failed to fetch analytics metrics:", err);
      setError(err.message || "Failed to load dashboard analytics.");
      toast({
        title: "Error",
        description: "Could not load analytics from the database.",
        variant: "destructive",
      });
    } finally {
      setIsLoading(false);
    }
  }, [toast]);

  return {
    analyticsData,
    isLoading,
    error,
    fetchAnalytics,
  };
}
