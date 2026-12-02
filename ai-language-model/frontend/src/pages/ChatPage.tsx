import { useEffect, useRef, useState } from "react";
import { Loader2 } from "lucide-react";
import { ChatInput } from "../components/ChatInput";
import { MessageBubble } from "../components/MessageBubble";
import { SettingsPanel } from "../components/SettingsPanel";
import { Sidebar } from "../components/Sidebar";
import { StatusBar } from "../components/StatusBar";
import { WelcomeScreen } from "../components/WelcomeScreen";
import { useConversations } from "../hooks/useConversations";
import { useModelStatus } from "../hooks/useModelStatus";
import { useTheme } from "../hooks/useTheme";
import { sendChatMessage } from "../services/apiClient";
import type { ChatMessage, GenerationParams } from "../types/api";

const DEFAULT_PARAMS: GenerationParams = {
  max_new_tokens: 80,
  temperature: 0.8,
  top_k: 40,
  top_p: 0.9,
  seed: null,
};

function makeId(): string {
  return crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
}

export function ChatPage() {
  const { theme, toggleTheme } = useTheme();
  const {
    health,
    modelInfo,
    backendConnected,
    isLoadingCheckpoint,
    statusError,
    refresh,
    switchCheckpoint,
  } = useModelStatus();

  const {
    conversations,
    activeConversation,
    activeId,
    setActiveId,
    startNewChat,
    appendMessage,
    clearActiveConversation,
    deleteConversation,
  } = useConversations();

  const [inputValue, setInputValue] = useState<string>("");
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(false);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [params, setParams] = useState<GenerationParams>(DEFAULT_PARAMS);

  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const messages = activeConversation?.messages ?? [];

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, isGenerating]);

  const handleSend = async (overridePrompt?: string) => {
    const text = (overridePrompt ?? inputValue).trim();
    if (!text || isGenerating) return;

    const targetChatId = activeId;
    const priorHistory = activeConversation?.messages ?? [];

    const userMsg: ChatMessage = {
      id: makeId(),
      role: "user",
      content: text,
      createdAt: new Date().toISOString(),
    };

    appendMessage(targetChatId, userMsg);
    if (!overridePrompt) {
      setInputValue("");
    }
    setIsGenerating(true);

    try {
      const result = await sendChatMessage(text, priorHistory, params);
      const aiMsg: ChatMessage = {
        id: makeId(),
        role: "assistant",
        content: result.response,
        createdAt: new Date().toISOString(),
        tokensGenerated: result.tokens_generated,
        durationMs: result.duration_ms,
      };
      appendMessage(targetChatId, aiMsg);
    } catch (err) {
      const errMsg: ChatMessage = {
        id: makeId(),
        role: "assistant",
        content:
          err instanceof Error
            ? `Error: ${err.message}`
            : "Error: Failed to get response from local model backend.",
        createdAt: new Date().toISOString(),
        isError: true,
      };
      appendMessage(targetChatId, errMsg);
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-zinc-900 dark:bg-zinc-950 dark:text-zinc-100">
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        modelInfo={modelInfo}
        theme={theme}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        onNewChat={startNewChat}
        onSelectChat={setActiveId}
        onDeleteChat={deleteConversation}
        onClearConversation={clearActiveConversation}
        onOpenSettings={() => setSettingsOpen(true)}
        onToggleTheme={toggleTheme}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <StatusBar
          backendConnected={backendConnected}
          health={health}
          modelInfo={modelInfo}
          onOpenSidebar={() => setSidebarOpen(true)}
          onOpenSettings={() => setSettingsOpen(true)}
          onRefreshStatus={() => void refresh()}
        />

        {statusError && !backendConnected && (
          <div className="border-b border-amber-500/30 bg-amber-500/10 px-4 py-2 text-center text-xs text-amber-700 dark:text-amber-300">
            Cannot reach FastAPI backend ({statusError}). Start Uvicorn on port 8000 and click refresh.
          </div>
        )}

        <div className="flex-1 overflow-y-auto px-4 py-6">
          {messages.length === 0 ? (
            <WelcomeScreen
              modelInfo={modelInfo}
              onSelectPrompt={(prompt) => void handleSend(prompt)}
            />
          ) : (
            <div className="mx-auto flex max-w-3xl flex-col gap-5">
              {messages.map((msg) => (
                <MessageBubble key={msg.id} message={msg} />
              ))}

              {isGenerating && (
                <div className="flex items-center gap-2.5 text-xs text-zinc-500 dark:text-zinc-400">
                  <Loader2 className="h-4 w-4 animate-spin text-emerald-500" />
                  <span>Generating autoregressive response...</span>
                </div>
              )}

              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <ChatInput
          value={inputValue}
          onChange={setInputValue}
          onSend={() => void handleSend()}
          disabled={isGenerating}
          isGenerating={isGenerating}
        />
      </main>

      <SettingsPanel
        isOpen={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        params={params}
        onChangeParams={setParams}
        modelInfo={modelInfo}
        isLoadingCheckpoint={isLoadingCheckpoint}
        onLoadCheckpoint={switchCheckpoint}
      />
    </div>
  );
}
