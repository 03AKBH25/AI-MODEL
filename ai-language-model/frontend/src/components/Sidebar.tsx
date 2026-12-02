import {
  Cpu,
  MessageSquare,
  Moon,
  Plus,
  Settings,
  Sun,
  Trash2,
  X,
} from "lucide-react";
import type { Conversation, ModelInfoResponse, ThemeMode } from "../types/api";

interface SidebarProps {
  conversations: Conversation[];
  activeId: string;
  modelInfo: ModelInfoResponse | null;
  theme: ThemeMode;
  isOpen: boolean;
  onClose: () => void;
  onNewChat: () => void;
  onSelectChat: (id: string) => void;
  onDeleteChat: (id: string) => void;
  onClearConversation: () => void;
  onOpenSettings: () => void;
  onToggleTheme: () => void;
}

function formatParams(count: number | null | undefined): string {
  if (!count) return "—";
  if (count >= 1_000_000) return `${(count / 1_000_000).toFixed(2)}M`;
  if (count >= 1_000) return `${(count / 1_000).toFixed(1)}K`;
  return String(count);
}

export function Sidebar({
  conversations,
  activeId,
  modelInfo,
  theme,
  isOpen,
  onClose,
  onNewChat,
  onSelectChat,
  onDeleteChat,
  onClearConversation,
  onOpenSettings,
  onToggleTheme,
}: SidebarProps) {
  return (
    <>
      {isOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/50 backdrop-blur-xs lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-zinc-200 bg-zinc-50 transition-transform duration-200 dark:border-zinc-800 dark:bg-zinc-900 lg:static lg:translate-x-0 ${
          isOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-3.5 dark:border-zinc-800">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-emerald-600 text-white shadow-sm">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
                My AI
              </h1>
              <p className="text-[11px] text-zinc-500 dark:text-zinc-400">
                Local Transformer LM
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-zinc-500 hover:bg-zinc-200 dark:hover:bg-zinc-800 lg:hidden"
            aria-label="Close sidebar"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* New Chat Button */}
        <div className="p-3">
          <button
            type="button"
            onClick={() => {
              onNewChat();
              onClose();
            }}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-zinc-300 bg-white px-3 py-2 text-sm font-medium text-zinc-800 shadow-xs transition hover:bg-zinc-100 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100 dark:hover:bg-zinc-700"
          >
            <Plus className="h-4 w-4" />
            New Chat
          </button>
        </div>

        {/* Chat History */}
        <div className="flex-1 overflow-y-auto px-2 pb-2">
          <div className="px-2 py-1.5 text-[11px] font-medium uppercase tracking-wider text-zinc-500 dark:text-zinc-400">
            Chat History
          </div>
          <nav className="space-y-1" aria-label="Chat history">
            {conversations.map((conv) => {
              const isActive = conv.id === activeId;
              return (
                <div
                  key={conv.id}
                  className={`group flex items-center justify-between rounded-lg px-2.5 py-2 text-sm transition ${
                    isActive
                      ? "bg-zinc-200/80 font-medium text-zinc-900 dark:bg-zinc-800 dark:text-zinc-100"
                      : "text-zinc-600 hover:bg-zinc-200/50 dark:text-zinc-400 dark:hover:bg-zinc-800/60"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      onSelectChat(conv.id);
                      onClose();
                    }}
                    className="flex min-w-0 flex-1 items-center gap-2 text-left"
                  >
                    <MessageSquare className="h-3.5 w-3.5 shrink-0 opacity-70" />
                    <span className="truncate">{conv.title}</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => onDeleteChat(conv.id)}
                    className="ml-1 rounded p-1 text-zinc-400 opacity-0 transition hover:bg-zinc-300 hover:text-red-600 group-hover:opacity-100 dark:hover:bg-zinc-700 dark:hover:text-red-400"
                    aria-label={`Delete ${conv.title}`}
                    title="Delete chat"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </nav>
        </div>

        {/* Model Info Card */}
        <div className="mx-3 mb-2 rounded-lg border border-zinc-200 bg-white p-3 text-xs dark:border-zinc-800 dark:bg-zinc-950/60">
          <div className="mb-1.5 flex items-center justify-between font-medium text-zinc-700 dark:text-zinc-300">
            <span>Model Information</span>
            <span
              className={`inline-block h-2 w-2 rounded-full ${
                modelInfo?.loaded ? "bg-emerald-500" : "bg-amber-500"
              }`}
            />
          </div>
          <dl className="space-y-1 text-[11px] text-zinc-500 dark:text-zinc-400">
            <div className="flex justify-between gap-2">
              <dt>Checkpoint</dt>
              <dd className="truncate font-mono text-zinc-700 dark:text-zinc-200">
                {modelInfo?.checkpoint_path?.split("/").pop() ?? "Not loaded"}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt>Parameters</dt>
              <dd className="font-mono text-zinc-700 dark:text-zinc-200">
                {formatParams(modelInfo?.parameter_count)}
              </dd>
            </div>
            <div className="flex justify-between">
              <dt>Vocab / Context</dt>
              <dd className="font-mono text-zinc-700 dark:text-zinc-200">
                {modelInfo?.vocab_size ?? "—"} / {modelInfo?.architecture?.block_size ?? "—"}
              </dd>
            </div>
          </dl>
        </div>

        {/* Bottom Actions */}
        <div className="space-y-1 border-t border-zinc-200 p-3 dark:border-zinc-800">
          <button
            type="button"
            onClick={onClearConversation}
            className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm text-zinc-600 transition hover:bg-zinc-200/70 dark:text-zinc-300 dark:hover:bg-zinc-800"
          >
            <Trash2 className="h-4 w-4" />
            Clear Conversation
          </button>
          <button
            type="button"
            onClick={onOpenSettings}
            className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm text-zinc-600 transition hover:bg-zinc-200/70 dark:text-zinc-300 dark:hover:bg-zinc-800"
          >
            <Settings className="h-4 w-4" />
            Model Settings
          </button>
          <button
            type="button"
            onClick={onToggleTheme}
            className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm text-zinc-600 transition hover:bg-zinc-200/70 dark:text-zinc-300 dark:hover:bg-zinc-800"
          >
            {theme === "dark" ? (
              <>
                <Sun className="h-4 w-4" />
                Light Mode
              </>
            ) : (
              <>
                <Moon className="h-4 w-4" />
                Dark Mode
              </>
            )}
          </button>
        </div>
      </aside>
    </>
  );
}
