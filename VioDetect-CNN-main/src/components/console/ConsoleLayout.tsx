import { NavLink, Outlet } from "react-router-dom";
import { StatusBar } from "./StatusBar";
import { useBrowserAlerts } from "@/hooks/useBrowserAlerts";

export const NAV_ITEMS = [
  { to: "/", label: "Monitoring Wall", end: true },
  { to: "/analyze", label: "Analyze Footage" },
  { to: "/log", label: "Incident Log" },
  { to: "/ops", label: "Operations Dashboard" },
  { to: "/alerts", label: "Alert Configuration" },
  { to: "/live", label: "Live Camera", tag: "UPGRADING" },
] as const;

function SideNav() {
  return (
    <nav
      aria-label="Main"
      className="print:hidden flex-[0_0_200px] px-3 py-4 bg-cc-nav border-r border-cc-line flex flex-col gap-1 max-md:flex-[1_1_100%] max-md:flex-row max-md:overflow-x-auto max-md:border-r-0 max-md:border-b max-md:py-2"
    >
      {NAV_ITEMS.map((item) => (
        <NavLink
          key={item.to}
          to={item.to}
          end={"end" in item ? item.end : false}
          className={({ isActive }) =>
            `block whitespace-nowrap px-3 py-[11px] rounded-md no-underline border focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent ${
              isActive
                ? "bg-cc-active border-cc-activeline text-cc-hi font-semibold"
                : "border-transparent text-cc-soft hover:text-cc-hi hover:bg-cc-panel"
            }`
          }
        >
          {item.label}
          {"tag" in item && <span className="font-mono text-[10px] text-cc-amber ml-1.5">{item.tag}</span>}
        </NavLink>
      ))}
      <div className="mt-auto pt-4 max-md:hidden">
        <NavLink
          to="/about"
          className="block px-3 py-[11px] rounded-md text-[11px] text-cc-faint no-underline hover:text-cc-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent"
        >
          About VioDetect
        </NavLink>
      </div>
    </nav>
  );
}

/** Shared frame of every console page: status bar on top, navigation on the left. */
export function ConsoleLayout() {
  useBrowserAlerts();
  return (
    <div className="console min-h-screen bg-cc-bg text-cc-text font-sans text-[13px] flex flex-col">
      <a
        href="#console-main"
        className="sr-only focus:not-sr-only focus:absolute focus:z-50 focus:m-2 focus:p-2 focus:bg-cc-panel focus:text-cc-hi"
      >
        Skip to content
      </a>
      <StatusBar />
      <div className="flex flex-wrap flex-1">
        <SideNav />
        <main id="console-main" className="flex-[999_1_640px] min-w-0 px-5 py-4 flex flex-col gap-3.5">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

export function PageTitle({ children, aside }: { children: React.ReactNode; aside?: React.ReactNode }) {
  return (
    <div className="flex justify-between items-baseline flex-wrap gap-2">
      <h1 className="m-0 text-lg font-semibold text-cc-hi">{children}</h1>
      {aside && <span className="font-mono text-xs text-cc-dim">{aside}</span>}
    </div>
  );
}
