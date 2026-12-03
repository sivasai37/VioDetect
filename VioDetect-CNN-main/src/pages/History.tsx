import React, { useState, useEffect, useMemo } from "react";
import {
  Trash2,
  ShieldAlert,
  ShieldCheck,
  Loader2,
  History as HistoryIcon,
  Search,
  Filter,
  FileVideo,
  Camera,
  RefreshCw,
  Clock,
  ArrowUpDown
} from "lucide-react";
import { DashboardLayout } from "@/components/layout/DashboardLayout";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useHistory } from "@/hooks/useHistory";
import { cn } from "@/lib/utils";

export default function HistoryPage() {
  const { historyList, isLoading, fetchHistory, deleteItem, clearAll } = useHistory();
  const [searchQuery, setSearchQuery] = useState("");
  const [filterType, setFilterType] = useState<"all" | "violent" | "non-violent" | "webcam" | "upload">("all");
  const [sortOrder, setSortOrder] = useState<"newest" | "oldest" | "confidence">("newest");

  useEffect(() => {
    void fetchHistory();
  }, [fetchHistory]);

  const filteredItems = useMemo(() => {
    return historyList
      .filter((item) => {
        // Search filter
        const query = searchQuery.toLowerCase();
        const matchesQuery =
          !query ||
          item.filename.toLowerCase().includes(query) ||
          item.detected_category.toLowerCase().includes(query) ||
          item.primary_prediction.toLowerCase().includes(query) ||
          String(item.id).includes(query);

        if (!matchesQuery) return false;

        // Category / source filter
        if (filterType === "violent") return item.primary_prediction === "Violent";
        if (filterType === "non-violent") return item.primary_prediction === "Non-Violent";
        if (filterType === "webcam") return item.filename === "Live Webcam Frame";
        if (filterType === "upload") return item.filename !== "Live Webcam Frame";
        return true;
      })
      .sort((a, b) => {
        if (sortOrder === "newest") return b.id - a.id;
        if (sortOrder === "oldest") return a.id - b.id;
        if (sortOrder === "confidence") return b.confidence_score - a.confidence_score;
        return 0;
      });
  }, [historyList, searchQuery, filterType, sortOrder]);

  return (
    <DashboardLayout
      title="Detection Log History"
      description="Historical log of all video uploads and live surveillance frames stored in SQLite database."
      action={
        <div className="flex items-center gap-2">
          <Button
            variant="outline"
            size="sm"
            onClick={() => fetchHistory()}
            className="rounded-xl text-xs gap-1.5 h-8 border-border bg-card hover:bg-muted"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Refresh</span>
          </Button>

          {historyList.length > 0 && (
            <Button
              variant="destructive"
              size="sm"
              onClick={() => {
                if (window.confirm("Are you sure you want to clear all history records?")) {
                  clearAll();
                }
              }}
              className="rounded-xl text-xs gap-1.5 h-8"
            >
              <Trash2 className="h-3 w-3" />
              <span>Clear History</span>
            </Button>
          )}
        </div>
      }
    >
      <div className="space-y-5 max-w-7xl mx-auto">
        {/* Search & Filter Toolbar */}
        <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 p-4 rounded-2xl border border-border bg-card shadow-sm">
          {/* Search Box */}
          <div className="relative flex-1 max-w-md">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <Input
              placeholder="Search by ID, category, filename..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-9 h-9 rounded-xl text-xs bg-muted/40 border-border"
            />
          </div>

          {/* Filter Pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={() => setFilterType("all")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-all",
                filterType === "all"
                  ? "bg-primary text-primary-foreground font-semibold shadow-sm"
                  : "bg-muted/60 text-muted-foreground hover:text-foreground"
              )}
            >
              All ({historyList.length})
            </button>
            <button
              onClick={() => setFilterType("violent")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-all",
                filterType === "violent"
                  ? "bg-red-500 text-white font-semibold shadow-sm"
                  : "bg-muted/60 text-muted-foreground hover:text-foreground"
              )}
            >
              Violent
            </button>
            <button
              onClick={() => setFilterType("non-violent")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-all",
                filterType === "non-violent"
                  ? "bg-emerald-500 text-white font-semibold shadow-sm"
                  : "bg-muted/60 text-muted-foreground hover:text-foreground"
              )}
            >
              Non-Violent
            </button>
            <button
              onClick={() => setFilterType("upload")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-all",
                filterType === "upload"
                  ? "bg-primary text-primary-foreground font-semibold shadow-sm"
                  : "bg-muted/60 text-muted-foreground hover:text-foreground"
              )}
            >
              Videos
            </button>
            <button
              onClick={() => setFilterType("webcam")}
              className={cn(
                "px-3 py-1.5 rounded-lg text-xs font-medium transition-all",
                filterType === "webcam"
                  ? "bg-primary text-primary-foreground font-semibold shadow-sm"
                  : "bg-muted/60 text-muted-foreground hover:text-foreground"
              )}
            >
              Webcam
            </button>
          </div>
        </div>

        {/* Data Table Card */}
        <div className="rounded-2xl border border-border bg-card shadow-sm overflow-hidden">
          {isLoading ? (
            <div className="flex flex-col items-center justify-center p-16 text-muted-foreground">
              <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
              <p className="text-xs font-semibold">Loading detection logs...</p>
            </div>
          ) : filteredItems.length === 0 ? (
            <div className="flex flex-col items-center justify-center p-16 text-center text-muted-foreground">
              <div className="mb-3 h-12 w-12 rounded-2xl bg-muted/60 border border-border flex items-center justify-center text-muted-foreground">
                <HistoryIcon className="h-6 w-6" />
              </div>
              <h4 className="text-sm font-bold text-foreground">No Records Found</h4>
              <p className="text-xs text-muted-foreground mt-1 max-w-sm">
                No logs match your active search or filter parameters.
              </p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-border bg-muted/50 text-muted-foreground font-semibold uppercase text-[10px] tracking-wider">
                    <th className="px-5 py-3.5">Log ID</th>
                    <th className="px-5 py-3.5">Source & Filename</th>
                    <th className="px-5 py-3.5">Threat Level</th>
                    <th className="px-5 py-3.5">Class Category</th>
                    <th className="px-5 py-3.5">Confidence</th>
                    <th className="px-5 py-3.5">Recorded Timestamp</th>
                    <th className="px-5 py-3.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border">
                  {filteredItems.map((item) => {
                    const isViolent = item.primary_prediction === "Violent";
                    const isWebcam = item.filename === "Live Webcam Frame";
                    return (
                      <tr
                        key={item.id}
                        className="hover:bg-muted/30 transition-colors"
                      >
                        <td className="px-5 py-3.5 font-mono text-muted-foreground font-semibold">
                          #{item.id}
                        </td>
                        <td className="px-5 py-3.5 font-medium text-foreground">
                          <div className="flex items-center gap-2 max-w-[240px]">
                            {isWebcam ? (
                              <span className="p-1 rounded bg-sky-500/10 text-sky-500">
                                <Camera className="h-3.5 w-3.5" />
                              </span>
                            ) : (
                              <span className="p-1 rounded bg-indigo-500/10 text-indigo-500">
                                <FileVideo className="h-3.5 w-3.5" />
                              </span>
                            )}
                            <span className="truncate" title={item.filename}>
                              {item.filename}
                            </span>
                          </div>
                        </td>
                        <td className="px-5 py-3.5">
                          <span
                            className={cn(
                              "inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[10px] font-bold border",
                              isViolent
                                ? "bg-red-500/10 text-red-600 dark:text-red-400 border-red-500/25"
                                : "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border-emerald-500/25"
                            )}
                          >
                            {isViolent ? (
                              <ShieldAlert className="h-3 w-3" />
                            ) : (
                              <ShieldCheck className="h-3 w-3" />
                            )}
                            <span>{item.primary_prediction}</span>
                          </span>
                        </td>
                        <td className="px-5 py-3.5 font-semibold text-foreground">
                          <span className="px-2 py-0.5 rounded bg-muted/60 border border-border/50">
                            {item.detected_category}
                          </span>
                        </td>
                        <td className="px-5 py-3.5 font-mono font-bold">
                          <span
                            className={cn(
                              item.confidence_score >= 0.7
                                ? "text-primary font-extrabold"
                                : "text-muted-foreground"
                            )}
                          >
                            {Math.round(item.confidence_score * 100)}%
                          </span>
                        </td>
                        <td className="px-5 py-3.5 text-muted-foreground flex items-center gap-1.5">
                          <Clock className="h-3 w-3 opacity-60" />
                          <span>{item.timestamp}</span>
                        </td>
                        <td className="px-5 py-3.5 text-right">
                          <Button
                            variant="ghost"
                            size="icon"
                            onClick={() => deleteItem(item.id)}
                            className="h-7 w-7 text-muted-foreground hover:text-red-500 hover:bg-red-500/10"
                            title="Delete log record"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </Button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Table Footer */}
          <div className="p-4 border-t border-border bg-muted/20 flex items-center justify-between text-xs text-muted-foreground">
            <span>
              Showing {filteredItems.length} of {historyList.length} total entries
            </span>
            <span className="font-mono text-[11px]">
              Database: SQLite • Synchronized
            </span>
          </div>
        </div>
      </div>
    </DashboardLayout>
  );
}
