import type { AdapterConfigSchema } from "@paperclipai/adapter-utils";
import { asString, parseObject } from "@paperclipai/adapter-utils/server-utils";
import {
  DEFAULT_OLLAMA_LOCAL_BASE_URL,
  DEFAULT_OLLAMA_LOCAL_NUM_CTX,
  DEFAULT_OLLAMA_LOCAL_TEMPERATURE,
  models,
} from "../index.js";

function sanitizeBaseUrl(raw: string): string {
  return raw.replace(/\/+$/, "");
}

export async function listOllamaModels(): Promise<Array<{ id: string; label: string }>> {
  const baseUrl = sanitizeBaseUrl(
    asString(process.env.OLLAMA_BASE_URL, DEFAULT_OLLAMA_LOCAL_BASE_URL),
  );
  try {
    const response = await fetch(`${baseUrl}/api/tags`, {
      method: "GET",
      headers: {
        accept: "application/json",
      },
    });
    if (!response.ok) return models;

    const payload = parseObject(await response.json());
    const discovered = (Array.isArray(payload.models) ? payload.models : [])
      .map((entry) => {
        const model = parseObject(entry);
        const name = asString(model.name, "").trim();
        return name ? { id: name, label: name } : null;
      })
      .filter((entry): entry is { id: string; label: string } => entry !== null);

    if (discovered.length === 0) return models;
    const merged = new Map<string, { id: string; label: string }>();
    for (const entry of discovered) merged.set(entry.id, entry);
    for (const entry of models) {
      if (!merged.has(entry.id)) merged.set(entry.id, entry);
    }
    return Array.from(merged.values());
  } catch {
    return models;
  }
}

export function getConfigSchema(): AdapterConfigSchema {
  return {
    fields: [
      {
        key: "instructionsFilePath",
        label: "Agent instructions file",
        type: "text",
        hint: "Absolute path to a markdown file (e.g. AGENTS.md) injected into the system prompt.",
      },
      {
        key: "baseUrl",
        label: "Ollama base URL",
        type: "text",
        default: DEFAULT_OLLAMA_LOCAL_BASE_URL,
        required: true,
        hint: "HTTP endpoint for local Ollama (for example http://127.0.0.1:11434).",
      },
      {
        key: "numCtx",
        label: "Context window (numCtx)",
        type: "number",
        default: DEFAULT_OLLAMA_LOCAL_NUM_CTX,
        hint: "Sent as options.num_ctx.",
      },
      {
        key: "temperature",
        label: "Temperature",
        type: "number",
        default: DEFAULT_OLLAMA_LOCAL_TEMPERATURE,
        hint: "Sent as options.temperature.",
      },
      {
        key: "keepAlive",
        label: "Keep alive",
        type: "text",
        hint: "Optional keep_alive value for Ollama (e.g. 5m).",
      },
      {
        key: "stream",
        label: "Request streaming",
        type: "toggle",
        default: false,
        hint: "Reserved for future streaming support; current MVP still runs non-streaming.",
      },
    ],
  };
}

export { execute } from "./execute.js";
export { testEnvironment } from "./test.js";
export { parseOllamaChatResponse, normalizeOllamaError, type OllamaErrorCode } from "./parse.js";
