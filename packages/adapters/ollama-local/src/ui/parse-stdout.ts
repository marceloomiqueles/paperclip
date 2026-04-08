import type { TranscriptEntry } from "@paperclipai/adapter-utils";

function safeJsonParse(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function asRecord(value: unknown): Record<string, unknown> | null {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return null;
  return value as Record<string, unknown>;
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function asNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

export function parseOllamaStdoutLine(line: string, ts: string): TranscriptEntry[] {
  const parsed = asRecord(safeJsonParse(line));
  if (!parsed) {
    return [{ kind: "stdout", ts, text: line }];
  }

  const response = asRecord(parsed.response);
  const text = asString(asRecord(response?.message)?.content, "").trim();
  const timings = asRecord(parsed.timingsMs);

  if (text) {
    return [{ kind: "assistant", ts, text }];
  }

  if (timings) {
    return [
      {
        kind: "result",
        ts,
        text: "ollama_response",
        inputTokens: asNumber(asRecord(response)?.prompt_eval_count, 0),
        outputTokens: asNumber(asRecord(response)?.eval_count, 0),
        cachedTokens: 0,
        costUsd: 0,
        subtype: "ollama",
        isError: false,
        errors: [],
      },
    ];
  }

  return [{ kind: "stdout", ts, text: line }];
}
