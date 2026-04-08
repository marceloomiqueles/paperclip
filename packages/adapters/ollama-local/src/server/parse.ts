import { asNumber, asString, parseObject } from "@paperclipai/adapter-utils/server-utils";

export type OllamaErrorCode =
  | "OLLAMA_UNREACHABLE"
  | "MODEL_NOT_FOUND"
  | "TIMEOUT"
  | "INVALID_REQUEST"
  | "UNKNOWN";

export interface ParsedOllamaSuccess {
  ok: true;
  model: string | null;
  summary: string;
  usage: {
    inputTokens: number;
    outputTokens: number;
    cachedInputTokens: number;
  };
  timingsMs: {
    total: number | null;
    load: number | null;
    promptEval: number | null;
    eval: number | null;
  };
  raw: Record<string, unknown>;
}

export interface ParsedOllamaFailure {
  ok: false;
  errorCode: OllamaErrorCode;
  errorMessage: string;
  raw: Record<string, unknown> | null;
}

export type ParsedOllamaResponse = ParsedOllamaSuccess | ParsedOllamaFailure;

function durationNsToMs(value: unknown): number | null {
  const ns = asNumber(value, Number.NaN);
  if (!Number.isFinite(ns) || ns < 0) return null;
  return Math.round((ns / 1_000_000) * 1000) / 1000;
}

function errorFromText(text: string): ParsedOllamaFailure {
  const normalized = text.trim();
  const lowered = normalized.toLowerCase();

  if (/(model|pull).*(not found|does not exist)|not found.*model/.test(lowered)) {
    return {
      ok: false,
      errorCode: "MODEL_NOT_FOUND",
      errorMessage: normalized || "Model not found in Ollama.",
      raw: null,
    };
  }

  if (/timeout|timed out|abort/.test(lowered)) {
    return {
      ok: false,
      errorCode: "TIMEOUT",
      errorMessage: normalized || "Request timed out.",
      raw: null,
    };
  }

  if (/invalid|bad request|malformed|json/.test(lowered)) {
    return {
      ok: false,
      errorCode: "INVALID_REQUEST",
      errorMessage: normalized || "Invalid request sent to Ollama.",
      raw: null,
    };
  }

  return {
    ok: false,
    errorCode: "UNKNOWN",
    errorMessage: normalized || "Unknown Ollama error.",
    raw: null,
  };
}

export function normalizeOllamaError(input: {
  error: unknown;
  status?: number;
  payload?: Record<string, unknown> | null;
}): ParsedOllamaFailure {
  const message = input.error instanceof Error ? input.error.message : String(input.error ?? "Unknown error");
  const payloadError = asString(input.payload?.error, "").trim();
  const bestMessage = payloadError || message || "Unknown error";

  if (input.error instanceof DOMException && input.error.name === "AbortError") {
    return {
      ok: false,
      errorCode: "TIMEOUT",
      errorMessage: "Request timed out.",
      raw: input.payload ?? null,
    };
  }

  if (input.status === 404 && payloadError) {
    return {
      ok: false,
      errorCode: "MODEL_NOT_FOUND",
      errorMessage: payloadError,
      raw: input.payload ?? null,
    };
  }

  if (typeof input.status === "number" && input.status >= 400 && input.status < 500) {
    const parsed = errorFromText(bestMessage);
    return {
      ...parsed,
      errorCode: parsed.errorCode === "UNKNOWN" ? "INVALID_REQUEST" : parsed.errorCode,
      raw: input.payload ?? null,
    };
  }

  if (
    /fetch failed|networkerror|econnrefused|enotfound|econnreset|unable to connect|connection refused/i.test(bestMessage)
  ) {
    return {
      ok: false,
      errorCode: "OLLAMA_UNREACHABLE",
      errorMessage: bestMessage,
      raw: input.payload ?? null,
    };
  }

  const parsed = errorFromText(bestMessage);
  return {
    ...parsed,
    raw: input.payload ?? null,
  };
}

export function parseOllamaChatResponse(payload: unknown): ParsedOllamaResponse {
  const rec = parseObject(payload);
  const message = parseObject(rec.message);
  const content = asString(message.content, "").trim();

  if (asString(rec.error, "").trim()) {
    const normalized = normalizeOllamaError({
      error: asString(rec.error, "").trim(),
      payload: rec,
    });
    return {
      ...normalized,
      raw: rec,
    };
  }

  return {
    ok: true,
    model: asString(rec.model, "").trim() || null,
    summary: content,
    usage: {
      inputTokens: asNumber(rec.prompt_eval_count, 0),
      outputTokens: asNumber(rec.eval_count, 0),
      cachedInputTokens: 0,
    },
    timingsMs: {
      total: durationNsToMs(rec.total_duration),
      load: durationNsToMs(rec.load_duration),
      promptEval: durationNsToMs(rec.prompt_eval_duration),
      eval: durationNsToMs(rec.eval_duration),
    },
    raw: rec,
  };
}
