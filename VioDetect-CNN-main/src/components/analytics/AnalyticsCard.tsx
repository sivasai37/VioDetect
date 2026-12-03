import { GlassCard } from "@/components/ui/glass-card";
import { cn } from "@/lib/utils";

type AnalyticsCardProps = {
  title: string;
  value: string | number;
  icon: React.ReactNode;
  accent?: "default" | "violent" | "safe";
};

export function AnalyticsCard({ title, value, icon, accent = "default" }: AnalyticsCardProps) {
  return (
    <GlassCard
      glow
      className={cn(
        "flex items-center gap-4 p-5 transition-transform duration-200 hover:-translate-y-0.5",
        accent === "violent" && "ring-1 ring-red-500/30",
        accent === "safe" && "ring-1 ring-emerald-500/30"
      )}
    >
      <div
        className={cn(
          "rounded-xl p-3 neon-ring",
          accent === "default" && "bg-white/5 text-primary",
          accent === "violent" && "bg-red-500/10 text-red-200",
          accent === "safe" && "bg-emerald-500/10 text-emerald-200"
        )}
      >
        {icon}
      </div>
      <div>
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          {title}
        </div>
        <div
          className={cn(
            "text-lg font-bold mt-0.5",
            accent === "default" && "text-foreground",
            accent === "violent" && "text-red-200",
            accent === "safe" && "text-emerald-200"
          )}
        >
          {value}
        </div>
      </div>
    </GlassCard>
  );
}
