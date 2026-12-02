export type ThemeMode = "dark" | "light";

export interface GenerationParams {
  max_new_tokens: number;
  temperature: number;
  top_k: number | null;
  top_p: number | null;
  seed: number | null;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  createdAt: string;
  tokensGenerated?: number;
  durationMs?: number;
  isError?: boolean;
}

export interface Conversation {
  id: string;
  title: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface CheckpointInfo {
  name: string;
  path: string;
  size_bytes: number;
}

export interface ModelArchitecture {
  vocab_size: number;
  block_size: number;
  n_layer: number;
  n_head: number;
  d_model: number;
  d_ff: number;
  dropout: number;
  bias: boolean;
  tie_weights: boolean;
}

export interface ModelInfoResponse {
  loaded: boolean;
  checkpoint_path: string | null;
  checkpoint_step: number | null;
  best_val_loss: number | null;
  device: string | null;
  tokenizer_type: string | null;
  vocab_size: number | null;
  parameter_count: number | null;
  architecture: ModelArchitecture | null;
  available_checkpoints: CheckpointInfo[];
}

export interface HealthResponse {
  status: "ok" | "degraded";
  backend_running: boolean;
  model_loaded: boolean;
  device: string | null;
  checkpoint: string | null;
  generating: boolean;
}

export interface GenerateResponse {
  prompt: string;
  response: string;
  full_text: string;
  tokens_generated: number;
  duration_ms: number;
  checkpoint: string;
  device: string;
}
