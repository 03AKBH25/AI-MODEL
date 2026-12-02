import { useCallback, useEffect, useState } from "react";
import type { ChatMessage, Conversation } from "../types/api";

const STORAGE_KEY = "my-ai-conversations";

function createEmptyConversation(): Conversation {
  return {
    id: crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`,
    title: "New Chat",
    updatedAt: new Date().toISOString(),
    messages: [],
  };
}

export function useConversations() {
  const [conversations, setConversations] = useState<Conversation[]>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Conversation[];
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed;
        }
      }
    } catch {
      // Ignore corrupt storage
    }
    return [createEmptyConversation()];
  });

  const [activeId, setActiveId] = useState<string>(() => conversations[0]?.id ?? "");

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
    } catch {
      // Ignore storage quota errors
    }
  }, [conversations]);

  const activeConversation =
    conversations.find((c) => c.id === activeId) ?? conversations[0];

  const startNewChat = useCallback(() => {
    const existingEmpty = conversations.find((c) => c.messages.length === 0);
    if (existingEmpty) {
      setActiveId(existingEmpty.id);
      return existingEmpty.id;
    }
    const fresh = createEmptyConversation();
    setConversations((prev) => [fresh, ...prev]);
    setActiveId(fresh.id);
    return fresh.id;
  }, [conversations]);

  const appendMessage = useCallback((conversationId: string, message: ChatMessage) => {
    setConversations((prev) =>
      prev.map((conv) => {
        if (conv.id !== conversationId) {
          return conv;
        }
        const isFirstUserMsg =
          conv.messages.length === 0 && message.role === "user";
        const nextTitle = isFirstUserMsg
          ? message.content.trim().slice(0, 36) || "New Chat"
          : conv.title;
        return {
          ...conv,
          title: nextTitle,
          updatedAt: new Date().toISOString(),
          messages: [...conv.messages, message],
        };
      })
    );
  }, []);

  const clearActiveConversation = useCallback(() => {
    if (!activeConversation) return;
    setConversations((prev) =>
      prev.map((c) =>
        c.id === activeConversation.id
          ? { ...c, title: "New Chat", messages: [], updatedAt: new Date().toISOString() }
          : c
      )
    );
  }, [activeConversation]);

  const deleteConversation = useCallback(
    (id: string) => {
      setConversations((prev) => {
        const filtered = prev.filter((c) => c.id !== id);
        if (filtered.length === 0) {
          const fresh = createEmptyConversation();
          setActiveId(fresh.id);
          return [fresh];
        }
        if (id === activeId) {
          setActiveId(filtered[0].id);
        }
        return filtered;
      });
    },
    [activeId]
  );

  const clearAllConversations = useCallback(() => {
    const fresh = createEmptyConversation();
    setConversations([fresh]);
    setActiveId(fresh.id);
  }, []);

  return {
    conversations,
    activeConversation,
    activeId: activeConversation?.id ?? activeId,
    setActiveId,
    startNewChat,
    appendMessage,
    clearActiveConversation,
    deleteConversation,
    clearAllConversations,
  };
}
