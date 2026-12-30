import { NavLink } from "react-router-dom";
import {
  BarChart3,
  HelpCircle,
  LayoutDashboard,
  RefreshCw,
  UserCheck,
} from "lucide-react";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/predict", label: "Predict", icon: UserCheck },
  { to: "/models", label: "Models", icon: BarChart3 },
  { to: "/faq", label: "FAQ", icon: HelpCircle },
];

const STATUS_STYLES = {
  connected: {
    dot: "bg-emerald-400",
    badge: "border-emerald-400/30 bg-emerald-500/15 text-white",
    label: "Connected",
  },
  disconnected: {
    dot: "bg-rose-400",
    badge: "border-rose-400/30 bg-rose-500/15 text-white",
    label: "Disconnected",
  },
  checking: {
    dot: "bg-amber-400",
    badge: "border-amber-400/30 bg-amber-500/15 text-white",
    label: "Checking",
  },
};

export default function Header({ healthStatus, onRefreshHealth }) {
  const style = STATUS_STYLES[healthStatus] || STATUS_STYLES.checking;

  return (
    <header className="sticky top-0 z-20">
      <div className="mx-auto grid h-14 max-w-6xl grid-cols-3 items-center px-4 py-3 sm:px-6">
        <div />

        <nav
          aria-label="Primary"
          className="flex items-center justify-center gap-1.5 rounded-full border border-white/15 bg-white/10 px-0 py-2 shadow-sm backdrop-blur-lg sm:gap-2"
        >
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              title={label}
              className={({ isActive }) =>
                `group flex items-center justify-center rounded-full px-3 py-1.5 text-sm font-medium text-white transition-all ${
                  isActive
                    ? "border border-white/25 bg-white/20 text-white shadow-sm"
                    : "text-white/75 hover:bg-white/10 hover:text-white focus-visible:bg-white/10 focus-visible:text-white focus-visible:outline-none"
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <Icon className="h-4 w-4 shrink-0 text-white" />
                  <span
                    className={`overflow-hidden whitespace-nowrap text-white transition-all duration-150 ${
                      isActive
                        ? "ml-2 max-w-24 opacity-100"
                        : "ml-0 max-w-0 opacity-0 group-hover:ml-2 group-hover:max-w-24 group-hover:opacity-100 group-focus-visible:ml-2 group-focus-visible:max-w-24 group-focus-visible:opacity-100"
                    }`}
                  >
                    {label}
                  </span>
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <div className="flex items-center justify-end gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium backdrop-blur-sm ${style.badge}`}
          >
            <span className={`h-2 w-2 rounded-full ${style.dot}`} />
            <span className="hidden sm:inline">{style.label}</span>
          </span>
          <button
            type="button"
            onClick={onRefreshHealth}
            title="Recheck backend health"
            className="rounded-full border border-white/15 bg-white/10 p-1.5 text-white backdrop-blur-sm hover:bg-white/20"
          >
            <RefreshCw className="h-3.5 w-3.5 text-white" />
          </button>
        </div>
      </div>
    </header>
  );
}
