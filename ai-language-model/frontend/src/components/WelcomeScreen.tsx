import { Sparkles } from "lucide-react";
import type { ModelInfoResponse } from "../types/api";

interface WelcomeScreenProps {
  modelInfo: ModelInfoResponse | null;
  onSelectPrompt: (prompt: string) => void;
}

const STARTER_PROMPTS = [
  "Maya opened",
  "Leo repaired",
  "At dawn,",
  "Dear Maya,",
];

export function WelcomeScreen({ modelInfo, onSelectPrompt }: WelcomeScreenProps) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center px-4 py-12 text-center">
      <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-emerald-600/15 text-emerald-600 dark:text-emerald-400">
        <Sparkles className="h-6 w-6" />
      </div>
      <h2 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        Welcome to My AI
      </h2>
      <p className="mt-2 max-w-md text-sm text-zinc-600 dark:text-zinc-400">
        Interact directly with your custom PyTorch decoder-only Transformer trained
        from scratch—running 100% locally with your own tokenizer and checkpoint.
      </p>

      {modelInfo?.loaded && (
        <div className="mt-4 inline-flex flex-wrap items-center justify-center gap-2 rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-1.5 text-xs text-zinc-600 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-300">
          <span>
            Active: <strong className="font-mono">{modelInfo.checkpoint_path}</strong>
          </span>
          <span>•</span>
          <span>{modelInfo.tokenizer_type}</span>
          <span>•</span>
          <span>{modelInfo.parameter_count?.toLocaleString()} params</span>
        </div>
      )}

      <div className="mt-8 grid w-full max-w-xl grid-cols-1 gap-2.5 sm:grid-cols-2">
        {STARTER_PROMPTS.map((prompt) => (
          <button
            key={prompt}
            type="button"
            onClick={() => onSelectPrompt(prompt)}
            className="rounded-xl border border-zinc-200 bg-white px-4 py-3 text-left text-sm text-zinc-700 transition hover:border-emerald-500/50 hover:bg-zinc-50 dark:border-zinc-800 dark:bg-zinc-900 dark:text-zinc-200 dark:hover:border-emerald-500/40 dark:hover:bg-zinc-800/80"
          >
            <span className="block text-[11px] font-medium uppercase tracking-wide text-zinc-400">
              Try prompt
            </span>
            <span className="mt-0.5 block font-medium">“{prompt}”</span>
          </button>
        ))}
      </div>
    </div>
  );
}
