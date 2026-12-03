import { useState, useCallback } from "react";
import { useToast } from "@/hooks/use-toast";
import { predictionApi } from "@/api/predictionApi";
import { HistoryItem } from "@/types";

export function useHistory() {
  const [historyList, setHistoryList] = useState<HistoryItem[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { toast } = useToast();

  const fetchHistory = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      const data = await predictionApi.getHistory();
      setHistoryList(data);
    } catch (err: any) {
      console.error("Failed to fetch detection history:", err);
      setError(err.message || "Failed to load history records.");
      toast({
        title: "Error",
        description: "Could not load history from the database.",
        variant: "destructive",
      });
    } finally {
      setIsLoading(false);
    }
  }, [toast]);

  const deleteItem = useCallback(async (id: number) => {
    try {
      await predictionApi.deleteHistoryItem(id);
      setHistoryList((prev) => prev.filter((item) => item.id !== id));
      toast({
        title: "Record Deleted",
        description: `Detection record ID ${id} was successfully removed.`,
      });
    } catch (err: any) {
      console.error(`Failed to delete record ${id}:`, err);
      toast({
        title: "Delete Error",
        description: "Failed to delete the detection record.",
        variant: "destructive",
      });
    }
  }, [toast]);

  const clearAll = useCallback(async () => {
    try {
      await predictionApi.clearHistory();
      setHistoryList([]);
      toast({
        title: "History Cleared",
        description: "All detection records have been deleted.",
      });
    } catch (err: any) {
      console.error("Failed to clear history:", err);
      toast({
        title: "Clear Error",
        description: "Failed to clear the detection history.",
        variant: "destructive",
      });
    }
  }, [toast]);

  return {
    historyList,
    isLoading,
    error,
    fetchHistory,
    deleteItem,
    clearAll,
  };
}
