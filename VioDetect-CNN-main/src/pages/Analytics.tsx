import React, { useEffect } from "react";
import {
  Activity,
  BrainCircuit,
  BarChart3,
  Calendar,
  Clock,
  ShieldAlert,
  ShieldCheck,
  TrendingUp,
  FileVideo,
  Loader2,
  PieChart as PieIcon,
  RefreshCw,
  Gauge
} from "lucide-react";
import {
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  BarChart as ReBarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  LineChart as ReLineChart,
  Line
} from "recharts";
import { DashboardLayout } from "@/components/layout/DashboardLayout";
import { Button } from "@/components/ui/button";
import { useAnalytics } from "@/hooks/useAnalytics";
import { useTheme } from "@/context/ThemeContext";

const THEME_COLORS = {
  violent: "#ef4444",
  nonViolent: "#10b981",
  bar: "#0ea5e9",
  trend: "#6366f1"
};

export default function AnalyticsPage() {
  const { analyticsData, isLoading, fetchAnalytics } = useAnalytics();
  const { theme } = useTheme();

  useEffect(() => {
    void fetchAnalytics();
  }, [fetchAnalytics]);

  const hasData = analyticsData && analyticsData.totalVideos > 0;

  // Pie chart data
  const pieData = analyticsData
    ? [
        { name: "Violent Incidents", value: analyticsData.violentVideos, color: THEME_COLORS.violent },
        { name: "Normal Footage", value: analyticsData.nonViolentVideos, color: THEME_COLORS.nonViolent },
      ]
    : [];

  // Bar chart data (Category Distribution)
  const barData = analyticsData
    ? Object.entries(analyticsData.categoryDistribution).map(([name, count]) => ({
        category: name,
        detections: count,
      }))
    : [];

  // Daily trend data
  const trendData = analyticsData?.dailyTrend || [];

  // Custom Recharts Tooltip
  const CustomTooltip = ({ active, payload, label }: any) => {
    if (active && payload && payload.length) {
      return (
        <div className="rounded-xl border border-border bg-card p-3 shadow-lg text-xs">
          <p className="font-bold text-foreground mb-1">{label || payload[0].name}</p>
          <p className="text-muted-foreground flex items-center gap-1.5 font-medium">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: payload[0].color || payload[0].fill }}
            />
            <span>Count: <strong className="text-foreground">{payload[0].value}</strong></span>
          </p>
        </div>
      );
    }
    return null;
  };

  return (
    <DashboardLayout
      title="Surveillance Analytics & Intelligence"
      description="Aggregated performance metrics, threat distribution, and timeline dynamics compiled from active SQLite logs."
      action={
        <Button
          variant="outline"
          size="sm"
          onClick={() => fetchAnalytics()}
          className="rounded-xl text-xs gap-1.5 h-8 border-border bg-card hover:bg-muted"
        >
          <RefreshCw className="h-3 w-3" />
          <span>Sync Analytics</span>
        </Button>
      }
    >
      <div className="space-y-6 max-w-7xl mx-auto">
        {isLoading ? (
          <div className="flex flex-col items-center justify-center p-24 text-muted-foreground">
            <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
            <p className="text-xs font-semibold">Aggregating metrics across database...</p>
          </div>
        ) : !hasData ? (
          <div className="flex flex-col items-center justify-center p-20 text-center rounded-2xl border border-border bg-card shadow-sm">
            <div className="h-14 w-14 rounded-2xl bg-muted/60 border border-border flex items-center justify-center text-muted-foreground mb-4">
              <BarChart3 className="h-7 w-7" />
            </div>
            <h3 className="text-base font-bold text-foreground mb-1">No Detection Records Yet</h3>
            <p className="text-xs text-muted-foreground max-w-md">
              Run video uploads or live camera streams to generate analytics graphs automatically.
            </p>
          </div>
        ) : (
          <>
            {/* Top Stat KPI Row */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="p-5 rounded-2xl border border-border bg-card shadow-sm">
                <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground block mb-2">
                  Total Analyzed
                </span>
                <div className="text-3xl font-extrabold text-foreground">
                  {analyticsData.totalVideos}
                </div>
                <div className="text-[11px] text-muted-foreground mt-1 flex items-center gap-1">
                  <Clock className="h-3 w-3 text-primary" />
                  <span>{analyticsData.todayDetections} logged today</span>
                </div>
              </div>

              <div className="p-5 rounded-2xl border border-border bg-card shadow-sm">
                <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground block mb-2">
                  Threat Ratio
                </span>
                <div className="text-3xl font-extrabold text-red-500">
                  {Math.round((analyticsData.violentVideos / analyticsData.totalVideos) * 100)}%
                </div>
                <div className="text-[11px] text-muted-foreground mt-1">
                  <span>{analyticsData.violentVideos} violent incidents</span>
                </div>
              </div>

              <div className="p-5 rounded-2xl border border-border bg-card shadow-sm">
                <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground block mb-2">
                  Safe Feeds
                </span>
                <div className="text-3xl font-extrabold text-emerald-500">
                  {Math.round((analyticsData.nonViolentVideos / analyticsData.totalVideos) * 100)}%
                </div>
                <div className="text-[11px] text-muted-foreground mt-1">
                  <span>{analyticsData.nonViolentVideos} normal activity rows</span>
                </div>
              </div>

              <div className="p-5 rounded-2xl border border-border bg-card shadow-sm">
                <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground block mb-2">
                  Mean Confidence
                </span>
                <div className="text-3xl font-extrabold text-foreground font-mono">
                  {analyticsData.averageConfidence}%
                </div>
                <div className="text-[11px] text-muted-foreground mt-1">
                  <span>Top class: <strong>{analyticsData.mostDetectedCategory}</strong></span>
                </div>
              </div>
            </div>

            {/* Visual Charts Grid */}
            <div className="grid gap-6 lg:grid-cols-2">
              {/* Chart 1: Threat Ratio Pie/Donut Chart */}
              <div className="p-5 md:p-6 rounded-2xl border border-border bg-card shadow-sm flex flex-col">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2.5">
                    <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                      <PieIcon className="h-4 w-4" />
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-foreground">
                        Threat Assessment Ratio
                      </h3>
                      <p className="text-[11px] text-muted-foreground">
                        Violent vs Non-Violent distribution
                      </p>
                    </div>
                  </div>
                </div>

                <div className="h-64 w-full flex items-center justify-center">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={pieData}
                        cx="50%"
                        cy="50%"
                        innerRadius={60}
                        outerRadius={90}
                        paddingAngle={4}
                        dataKey="value"
                      >
                        {pieData.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip content={<CustomTooltip />} />
                      <Legend
                        verticalAlign="bottom"
                        height={36}
                        formatter={(val) => (
                          <span className="text-xs font-medium text-foreground">{val}</span>
                        )}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Chart 2: Daily Activity Trend Line */}
              <div className="p-5 md:p-6 rounded-2xl border border-border bg-card shadow-sm flex flex-col">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-2.5">
                    <div className="h-8 w-8 rounded-lg bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-500">
                      <TrendingUp className="h-4 w-4" />
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-foreground">
                        Historical Logging Timeline
                      </h3>
                      <p className="text-[11px] text-muted-foreground">
                        Detections ingested over time
                      </p>
                    </div>
                  </div>
                </div>

                <div className="h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <ReLineChart data={trendData} margin={{ top: 10, right: 20, left: -20, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" opacity={0.15} stroke="currentColor" />
                      <XAxis dataKey="date" tick={{ fontSize: 11, fill: "currentColor" }} opacity={0.6} />
                      <YAxis tick={{ fontSize: 11, fill: "currentColor" }} opacity={0.6} />
                      <Tooltip content={<CustomTooltip />} />
                      <Line
                        type="monotone"
                        dataKey="count"
                        stroke="#0ea5e9"
                        strokeWidth={2.5}
                        dot={{ r: 4, fill: "#0ea5e9" }}
                        activeDot={{ r: 6 }}
                      />
                    </ReLineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            {/* Chart 3: Category Breakdown Bar Chart */}
            <div className="p-5 md:p-6 rounded-2xl border border-border bg-card shadow-sm">
              <div className="flex items-center justify-between mb-4">
                <div className="flex items-center gap-2.5">
                  <div className="h-8 w-8 rounded-lg bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-500">
                    <BarChart3 className="h-4 w-4" />
                  </div>
                  <div>
                    <h3 className="text-sm font-bold text-foreground">
                      Category-Wise Detection Frequency
                    </h3>
                    <p className="text-[11px] text-muted-foreground">
                      Number of recorded frames/videos attributed to each UCF-14 class
                    </p>
                  </div>
                </div>
              </div>

              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ReBarChart data={barData} margin={{ top: 10, right: 20, left: -20, bottom: 25 }}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.15} stroke="currentColor" />
                    <XAxis
                      dataKey="category"
                      angle={-25}
                      textAnchor="end"
                      interval={0}
                      tick={{ fontSize: 10, fill: "currentColor" }}
                      opacity={0.7}
                    />
                    <YAxis tick={{ fontSize: 11, fill: "currentColor" }} opacity={0.6} />
                    <Tooltip content={<CustomTooltip />} />
                    <Bar
                      dataKey="detections"
                      fill="#0284c7"
                      radius={[6, 6, 0, 0]}
                    />
                  </ReBarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </>
        )}
      </div>
    </DashboardLayout>
  );
}
