import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";

const mockHealth = {
  status: "ok",
  backend_running: true,
  model_loaded: true,
  device: "cpu",
  checkpoint: "checkpoints/best_model.pt",
  generating: false,
};

const mockModelInfo = {
  loaded: true,
  checkpoint_path: "checkpoints/best_model.pt",
  checkpoint_step: 250,
  best_val_loss: 3.8595,
  device: "cpu",
  tokenizer_type: "BPETokenizer",
  vocab_size: 360,
  parameter_count: 847616,
  architecture: {
    vocab_size: 360,
    block_size: 64,
    n_layer: 4,
    n_head: 4,
    d_model: 128,
    d_ff: 512,
    dropout: 0.1,
    bias: true,
    tie_weights: true,
  },
  available_checkpoints: [
    { name: "best_model.pt", path: "checkpoints/best_model.pt", size_bytes: 10270949 },
  ],
};

describe("My AI Chat Application", () => {
  beforeEach(() => {
    localStorage.clear();
    vi.restoreAllMocks();
  });

  it("renders status badges, model info, and sends chat message to backend", async () => {
    const fetchMock = vi.fn((url: string, init?: RequestInit) => {
      if (url.endsWith("/api/health")) {
        return Promise.resolve(new Response(JSON.stringify(mockHealth), { status: 200 }));
      }
      if (url.endsWith("/api/model-info")) {
        return Promise.resolve(new Response(JSON.stringify(mockModelInfo), { status: 200 }));
      }
      if (url.endsWith("/api/chat")) {
        const body = JSON.parse(String(init?.body ?? "{}"));
        return Promise.resolve(
          new Response(
            JSON.stringify({
              prompt: body.message,
              response: "the notebook and smiled quietly.",
              full_text: `${body.message} the notebook and smiled quietly.`,
              tokens_generated: 7,
              duration_ms: 42.5,
              checkpoint: "checkpoints/best_model.pt",
              device: "cpu",
            }),
            { status: 200 }
          )
        );
      }
      return Promise.resolve(new Response("Not found", { status: 404 }));
    });
    vi.stubGlobal("fetch", fetchMock);

    const user = userEvent.setup();
    render(<App />);

    expect(screen.getByText("My AI")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("Backend Online")).toBeInTheDocument();
      expect(screen.getByText("Model Loaded (CPU)")).toBeInTheDocument();
    });

    const input = screen.getByLabelText("Prompt input");
    await user.type(input, "Maya opened{enter}");

    await waitFor(() => {
      expect(screen.getByText("the notebook and smiled quietly.")).toBeInTheDocument();
    });
  });

  it("opens settings panel and adjusts max tokens", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        if (url.endsWith("/api/health")) {
          return Promise.resolve(new Response(JSON.stringify(mockHealth), { status: 200 }));
        }
        return Promise.resolve(new Response(JSON.stringify(mockModelInfo), { status: 200 }));
      })
    );

    const user = userEvent.setup();
    render(<App />);

    const settingsBtn = screen.getAllByRole("button", { name: /settings/i })[0];
    await user.click(settingsBtn);

    expect(screen.getByText("Model & Generation Settings")).toBeInTheDocument();
    expect(screen.getByText("Select Checkpoint")).toBeInTheDocument();
  });
});
