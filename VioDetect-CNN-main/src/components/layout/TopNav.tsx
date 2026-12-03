import { Link, NavLink } from "react-router-dom";
import { Shield, LayoutDashboard } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { ThemeToggle } from "@/components/common/ThemeToggle";

type TopNavProps = {
  variant?: "landing" | "dashboard";
};

const links = [
  { label: "About", href: "/#about" },
  { label: "Features", href: "/#features" },
  { label: "How It Works", href: "/#how-it-works" },
  { label: "Tech Stack", href: "/#tech" },
  { label: "Dashboard", href: "/dashboard" },
  { label: "History", href: "/history" },
  { label: "Analytics", href: "/analytics" },
  { label: "Settings", href: "/settings" },
];

export function TopNav({ variant = "landing" }: TopNavProps) {
  return (
    <nav className="sticky top-0 z-50 border-b border-border bg-card/70 backdrop-blur-xl">
      <div className="container mx-auto flex items-center justify-between px-4 py-3">
        <Link to="/" className="flex items-center gap-2.5">
          <span className="relative inline-flex h-9 w-9 items-center justify-center rounded-xl bg-primary/10 border border-primary/20 text-primary shadow-sm">
            <Shield className="h-5 w-5" />
          </span>
          <span
            className="text-lg font-extrabold tracking-tight text-foreground flex items-center gap-1.5"
            style={{ fontFamily: "'Space Grotesk', sans-serif" }}
          >
            VioDetect <span className="text-[10px] uppercase font-bold px-1.5 py-0.5 rounded bg-primary/15 text-primary border border-primary/20">AI v2.0</span>
          </span>
        </Link>

        <div className="hidden items-center gap-6 md:flex">
          {links.map((l) =>
            l.href.startsWith("/#") ? (
              <a
                key={l.label}
                href={l.href}
                className="text-xs font-semibold text-muted-foreground transition-colors hover:text-foreground"
              >
                {l.label}
              </a>
            ) : (
              <NavLink
                key={l.label}
                to={l.href}
                className={({ isActive }) =>
                  cn(
                    "text-xs font-semibold transition-colors hover:text-foreground",
                    isActive ? "text-primary font-bold" : "text-muted-foreground"
                  )
                }
              >
                {l.label}
              </NavLink>
            )
          )}
        </div>

        <div className="flex items-center gap-3">
          <ThemeToggle />

          {variant === "dashboard" ? (
            <Link to="/">
              <Button
                variant="outline"
                size="sm"
                className="rounded-xl border-border bg-card text-foreground hover:bg-muted text-xs h-8"
              >
                Project Landing
              </Button>
            </Link>
          ) : (
            <Link to="/dashboard">
              <Button
                size="sm"
                className="rounded-xl bg-primary text-primary-foreground shadow-sm hover:shadow-md text-xs h-8 font-semibold"
              >
                <LayoutDashboard className="mr-1.5 h-3.5 w-3.5" />
                Open Dashboard
              </Button>
            </Link>
          )}
        </div>
      </div>
    </nav>
  );
}
