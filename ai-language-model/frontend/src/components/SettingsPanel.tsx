import { useEffect, useState } from "react";
import { CheckCircle2, Loader2, X } from "lucide-react";
import type { GenerationParams, ModelInfoResponse } from "../types/api";

interface SettingsPanelProps {
  isOpen: boolean;
  onClose: () => void;
  params: GenerationParams;
  onChangeParams: (next: GenerationParams) => void;
  modelInfo: ModelInfoResponse | null;
  isLoadingCheckpoint: boolean;
  onLoadCheckpoint: (path: string) => Promise<void>;
}

export function SettingsPanel({
  isOpen,
  onClose,
  params,
  onChangeParams,
  modelInfo,
  isLoadingCheckpoint,
  onLoadCheckpoint,
}: SettingsPanelProps) {
  const [selectedCheckpoint, setSelectedCheckpoint] = useState<string>(
    modelInfo?.checkpoint_path ?? modelInfo?.available_checkpoints[0]?.path ?? ""
  );
  const [loadMessage, setLoadMessage] = useState<string | null>(null);

  useEffect(() => {
    if (modelInfo?.checkpoint_path) {
      setSelectedCheckpoint(modelInfo.checkpoint_path);
    } else if (modelInfo?.available_checkpoints.length && !selectedCheckpoint) {
      setSelectedCheckpoint(modelInfo.available_checkpoints[0].path);
    }
  }, [modelInfo, selectedCheckpoint]);

  if (!isOpen) return null;

  const handleLoadClick = async () => {
    if (!selectedCheckpoint) return;
    setLoadMessage(null);
    try {
      await onLoadCheckpoint(selectedCheckpoint);
      setLoadMessage("Checkpoint loaded.");
    } catch (err) {
      setLoadMessage(err instanceof Error ? err.message : "Load failed");
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/40 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-sm flex-col border-l border-zinc-200 bg-white shadow-xl dark:border-zinc-800 dark:bg-zinc-950">
        <div className="flex items-center justify-between border-b border-zinc-200 px-5 py-4 dark:border-zinc-800">
          <div>
            <h2 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
              Model &amp; Generation Settings
            </h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Tune autoregressive sampling &amp; checkpoints
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800"
            aria-label="Close settings"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 space-y-6 overflow-y-auto p-5 text-sm">
          {/* Checkpoint Loader */}
          <section className="space-y-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
              Active Model Checkpoint
            </h3>
            <div className="rounded-lg border border-zinc-200 bg-zinc-50 p-3 text-xs dark:border-zinc-800 dark:bg-zinc-900">
              <div className="flex items-center justify-between">
                <span className="text-zinc-500 dark:text-zinc-400">Status</span>
                <span className="font-medium text-emerald-600 dark:text-emerald-400">
                  {modelInfo?.loaded ? "Loaded" : "Unloaded"}
                </span>
              </div>
              <div className="mt-1 flex items-center justify-between">
                <span className="text-zinc-500 dark:text-zinc-400">Device</span>
                <span className="font-mono uppercase">{modelInfo?.device ?? "—"}</span>
              </div>
              <div className="mt-1 flex items-center justify-between">
                <span className="text-zinc-500 dark:text-zinc-400">Step / Val Loss</span>
                <span className="font-mono">
                  {modelInfo?.checkpoint_step ?? "—"} /{" "}
                  {modelInfo?.best_val_loss?.toFixed(4) ?? "—"}
                </span>
              </div>
            </div>

            {modelInfo?.available_checkpoints.length ? (
              <div className="space-y-2">
                <label
                  htmlFor="checkpoint-select"
                  className="block text-xs font-medium text-zinc-700 dark:text-zinc-300"
                >
                  Select Checkpoint
                </label>
                <div className="flex gap-2">
                  <select
                    id="checkpoint-select"
                    value={selectedCheckpoint}
                    onChange={(e) => setSelectedCheckpoint(e.target.value)}
                    className="flex-1 rounded-lg border border-zinc-300 bg-white px-2.5 py-2 text-xs text-zinc-900 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                  >
                    {modelInfo.available_checkpoints.map((ckpt) => (
                      <option key={ckpt.path} value={ckpt.path}>
                        {ckpt.name} ({(ckpt.size_bytes / (1024 * 1024)).toFixed(1)} MB)
                      </option>
                    ))}
                  </select>
                  <button
                    type="button"
                    disabled={isLoadingCheckpoint || !selectedCheckpoint}
                    onClick={() => void handleLoadClick()}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-zinc-900 px-3 py-2 text-xs font-medium text-white transition hover:bg-zinc-700 disabled:opacity-50 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-zinc-300"
                  >
                    {isLoadingCheckpoint ? (
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    ) : (
                      "Load"
                    )}
                  </button>
                </div>
                {loadMessage && (
                  <p className="flex items-center gap-1 text-xs text-emerald-600 dark:text-emerald-400">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    {loadMessage}
                  </p>
                )}
              </div>
            ) : null}
          </section>

          {/* Sampling Controls */}
          <section className="space-y-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
              Generation Parameters
            </h3>

            {/* Temperature */}
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <label htmlFor="temp-slider" className="font-medium">
                  Temperature
                </label>
                <span className="font-mono text-zinc-500">
                  {params.temperature.toFixed(2)}
                </span>
              </div>
              <input
                id="temp-slider"
                type="range"
                min={0}
                max={1.8}
                step={0.05}
                value={params.temperature}
                onChange={(e) =>
                  onChangeParams({ ...params, temperature: Number(e.target.value) })
                }
                className="w-full accent-emerald-600"
              />
              <p className="mt-0.5 text-[11px] text-zinc-400">
                0.0 = greedy deterministic, 0.7–0.9 = balanced, &gt;1.2 = creative/noisy
              </p>
            </div>

            {/* Top-k */}
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <label htmlFor="topk-slider" className="font-medium">
                  Top-k
                </label>
                <span className="font-mono text-zinc-500">{params.top_k ?? 40}</span>
              </div>
              <input
                id="topk-slider"
                type="range"
                min={1}
                max={200}
                step={1}
                value={params.top_k ?? 40}
                onChange={(e) =>
                  onChangeParams({ ...params, top_k: Number(e.target.value) })
                }
                className="w-full accent-emerald-600"
              />
            </div>

            {/* Top-p */}
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <label htmlFor="topp-slider" className="font-medium">
                  Top-p (Nucleus)
                </label>
                <span className="font-mono text-zinc-500">
                  {(params.top_p ?? 0.9).toFixed(2)}
                </span>
              </div>
              <input
                id="topp-slider"
                type="range"
                min={0.1}
                max={1.0}
                step={0.05}
                value={params.top_p ?? 0.9}
                onChange={(e) =>
                  onChangeParams({ ...params, top_p: Number(e.target.value) })
                }
                className="w-full accent-emerald-600"
              />
            </div>

            {/* Max Tokens */}
            <div>
              <div className="mb-1 flex justify-between text-xs">
                <label htmlFor="max-tokens-slider" className="font-medium">
                  Max New Tokens
                </label>
                <span className="font-mono text-zinc-500">{params.max_new_tokens}</span>
              </div>
              <input
                id="max-tokens-slider"
                type="range"
                min={10}
                max={256}
                step={5}
                value={params.max_new_tokens}
                onChange={(e) =>
                  onChangeParams({
                    ...params,
                    max_new_tokens: Number(e.target.value),
                  })
                }
                className="w-full accent-emerald-600"
              />
            </div>

            {/* Optional Seed */}
            <div>
              <label
                htmlFor="seed-input"
                className="mb-1 block text-xs font-medium text-zinc-700 dark:text-zinc-300"
              >
                Random Seed (optional)
              </label>
              <input
                id="seed-input"
                type="number"
                placeholder="Leave blank for random"
                value={params.seed ?? ""}
                onChange={(e) => {
                  const val = e.target.value.trim();
                  onChangeParams({
                    ...params,
                    seed: val === "" ? null : Number(val),
                  });
                }}
                className="w-full rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs dark:border-zinc-700 dark:bg-zinc-900"
              />
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
