import { Activity, Cpu, Menu, RefreshCw, SlidersHorizontal } from "lucide-react";
import type { HealthResponse, ModelInfoResponse } from "../types/api";

interface StatusBarProps {
  backendConnected: boolean;
  health: HealthResponse | null;
  modelInfo: ModelInfoResponse | null;
  onOpenSidebar: () => void;
  onOpenSettings: () => void;
  onRefreshStatus: () => void;
}

export function StatusBar({
  backendConnected,
  health,
  modelInfo,
  onOpenSidebar,
  onOpenSettings,
  onRefreshStatus,
}: StatusBarProps) {
  const modelLoaded = Boolean(health?.model_loaded ?? modelInfo?.loaded);
  const deviceLabel = (health?.device ?? modelInfo?.device ?? "—").toUpperCase();
  const paramCount = modelInfo?.parameter_count
    ? modelInfo.parameter_count.toLocaleString()
    : "—";

  return (
    <header className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-200 bg-white/80 px-4 py-2.5 backdrop-blur-sm dark:border-zinc-800 dark:bg-zinc-950/80">
      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={onOpenSidebar}
          className="rounded-lg p-1.5 text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800 lg:hidden"
          aria-label="Open sidebar"
        >
          <Menu className="h-5 w-5" />
        </button>

        {/* System Status Badges */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium ${
              backendConnected
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-400"
                : "border-red-500/30 bg-red-500/10 text-red-700 dark:text-red-400"
            }`}
          >
            <Activity className="h-3 w-3" />
            {backendConnected ? "Backend Online" : "Backend Offline"}
          </span>

          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 font-medium ${
              modelLoaded
                ? "border-blue-500/30 bg-blue-500/10 text-blue-700 dark:text-blue-400"
                : "border-amber-500/30 bg-amber-500/10 text-amber-700 dark:text-amber-400"
            }`}
          >
            <Cpu className="h-3 w-3" />
            {modelLoaded ? `Model Loaded (${deviceLabel})` : "Model Unloaded"}
          </span>

          <span className="hidden rounded-full border border-zinc-200 bg-zinc-100 px-2.5 py-0.5 font-mono text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300 sm:inline-flex">
            {paramCount} params
          </span>
        </div>
      </div>

      <div className="flex items-center gap-1.5">
        <button
          type="button"
          onClick={onRefreshStatus}
          className="rounded-lg p-1.5 text-zinc-500 transition hover:bg-zinc-100 hover:text-zinc-800 dark:text-zinc-400 dark:hover:bg-zinc-800 dark:hover:text-zinc-100"
          title="Refresh system status"
          aria-label="Refresh system status"
        >
          <RefreshCw className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={onOpenSettings}
          className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-xs font-medium text-zinc-700 transition hover:bg-zinc-100 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:bg-zinc-800"
        >
          <SlidersHorizontal className="h-3.5 w-3.5" />
          Settings
        </button>
      </div>
    </header>
  );
}
