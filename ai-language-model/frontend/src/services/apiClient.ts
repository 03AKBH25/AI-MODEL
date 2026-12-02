import type {
  ChatMessage,
  GenerateResponse,
  GenerationParams,
  HealthResponse,
  ModelInfoResponse,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const data = (await response.json()) as { detail?: string };
      if (data?.detail) {
        detail = data.detail;
      }
    } catch {
      // Ignore non-JSON error bodies
    }
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchModelInfo(): Promise<ModelInfoResponse> {
  return requestJson<ModelInfoResponse>("/api/model-info");
}

export function sendChatMessage(
  message: string,
  history: ChatMessage[],
  params: GenerationParams
): Promise<GenerateResponse> {
  return requestJson<GenerateResponse>("/api/chat", {
    method: "POST",
    body: JSON.stringify({
      message,
      history: history
        .filter((m) => !m.isError)
        .map((m) => ({ role: m.role, content: m.content })),
      params,
    }),
  });
}

export function generateText(
  prompt: string,
  params: GenerationParams
): Promise<GenerateResponse> {
  return requestJson<GenerateResponse>("/api/generate", {
    method: "POST",
    body: JSON.stringify({
      prompt,
      ...params,
    }),
  });
}

export function loadModelCheckpoint(
  checkpointPath: string,
  device?: string
): Promise<ModelInfoResponse> {
  return requestJson<ModelInfoResponse>("/api/model/load", {
    method: "POST",
    body: JSON.stringify({
      checkpoint_path: checkpointPath,
      device: device || null,
    }),
  });
}
