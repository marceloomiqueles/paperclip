import type {
  AdapterEnvironmentCheck,
  AdapterEnvironmentTestContext,
  AdapterEnvironmentTestResult,
} from "@paperclipai/adapter-utils";
import { asNumber, asString, parseObject } from "@paperclipai/adapter-utils/server-utils";
import {
  DEFAULT_OLLAMA_LOCAL_BASE_URL,
  DEFAULT_OLLAMA_LOCAL_MODEL,
  DEFAULT_OLLAMA_LOCAL_TIMEOUT_SEC,
} from "../index.js";
import { normalizeOllamaError, parseOllamaChatResponse } from "./parse.js";

function summarizeStatus(checks: AdapterEnvironmentCheck[]): AdapterEnvironmentTestResult["status"] {
  if (checks.some((check) => check.level === "error")) return "fail";
  if (checks.some((check) => check.level === "warn")) return "warn";
  return "pass";
}

function sanitizeBaseUrl(raw: string): string {
  return raw.replace(/\/+$/, "");
}

async function fetchJsonWithTimeout(
  url: string,
  init: RequestInit,
  timeoutSec: number,
): Promise<{ status: number; ok: boolean; json: unknown }> {
  const controller = new AbortController();
  const shouldTimeout = Number.isFinite(timeoutSec) && timeoutSec > 0;
  const timeout = shouldTimeout
    ? setTimeout(() => controller.abort(), timeoutSec * 1000)
    : null;
  try {
    const response = await fetch(url, {
      ...init,
      ...(shouldTimeout ? { signal: controller.signal } : {}),
    });
    let json: unknown = {};
    try {
      json = await response.json();
    } catch {
      json = {};
    }
    return {
      status: response.status,
      ok: response.ok,
      json,
    };
  } finally {
    if (timeout) clearTimeout(timeout);
  }
}

function modelListFromTags(payload: unknown): string[] {
  const rec = parseObject(payload);
  const models = Array.isArray(rec.models) ? rec.models : [];
  return models
    .map((entry) => {
      const item = parseObject(entry);
      return asString(item.name, "").trim();
    })
    .filter(Boolean);
}

function resolveModelName(
  configuredModel: string,
  installedModels: string[],
): {
  resolved: string | null;
  mode: "exact" | "base_match_unique" | "base_match_ambiguous" | "missing";
  matches: string[];
} {
  if (installedModels.includes(configuredModel)) {
    return { resolved: configuredModel, mode: "exact", matches: [configuredModel] };
  }
  const prefixMatches = installedModels.filter((name) => name.startsWith(`${configuredModel}:`));
  if (prefixMatches.length > 0) {
    if (prefixMatches.length === 1) {
      return { resolved: prefixMatches[0], mode: "base_match_unique", matches: prefixMatches };
    }
    return { resolved: prefixMatches[0], mode: "base_match_ambiguous", matches: prefixMatches };
  }
  return { resolved: null, mode: "missing", matches: [] };
}

export async function testEnvironment(
  ctx: AdapterEnvironmentTestContext,
): Promise<AdapterEnvironmentTestResult> {
  const checks: AdapterEnvironmentCheck[] = [];
  const config = parseObject(ctx.config);

  const baseUrlRaw = asString(config.baseUrl, DEFAULT_OLLAMA_LOCAL_BASE_URL);
  const baseUrl = sanitizeBaseUrl(baseUrlRaw.trim());
  const model = asString(config.model, DEFAULT_OLLAMA_LOCAL_MODEL).trim() || DEFAULT_OLLAMA_LOCAL_MODEL;
  const configuredTimeoutSec = asNumber(config.timeoutSec, DEFAULT_OLLAMA_LOCAL_TIMEOUT_SEC);
  const timeoutSec = configuredTimeoutSec > 0 ? Math.max(5, configuredTimeoutSec) : 30;

  let parsedBaseUrl: URL | null = null;
  try {
    parsedBaseUrl = new URL(baseUrl);
    if (parsedBaseUrl.protocol !== "http:" && parsedBaseUrl.protocol !== "https:") {
      checks.push({
        code: "ollama_base_url_protocol_invalid",
        level: "error",
        message: `Unsupported baseUrl protocol: ${parsedBaseUrl.protocol}`,
        hint: "Use http:// or https:// for Ollama baseUrl.",
      });
    } else {
      checks.push({
        code: "ollama_base_url_valid",
        level: "info",
        message: `Configured baseUrl: ${baseUrl}`,
      });
    }
  } catch {
    checks.push({
      code: "ollama_base_url_invalid",
      level: "error",
      message: `Invalid baseUrl: ${baseUrlRaw}`,
      hint: "Set adapterConfig.baseUrl to a valid URL, e.g. http://127.0.0.1:11434",
    });
  }

  if (!parsedBaseUrl || checks.some((check) => check.level === "error")) {
    return {
      adapterType: ctx.adapterType,
      status: summarizeStatus(checks),
      checks,
      testedAt: new Date().toISOString(),
    };
  }

  const tagsUrl = `${baseUrl}/api/tags`;
  let tagsPayload: unknown = null;
  try {
    const tagsResponse = await fetchJsonWithTimeout(
      tagsUrl,
      {
        method: "GET",
        headers: {
          accept: "application/json",
        },
      },
      timeoutSec,
    );
    tagsPayload = tagsResponse.json;

    if (!tagsResponse.ok) {
      const normalized = normalizeOllamaError({
        error: `Ollama /api/tags failed with status ${tagsResponse.status}`,
        status: tagsResponse.status,
        payload: parseObject(tagsPayload),
      });
      checks.push({
        code: "ollama_connectivity_failed",
        level: "error",
        message: normalized.errorMessage,
        hint: "Start Ollama and confirm the server is reachable from this machine.",
      });
    } else {
      checks.push({
        code: "ollama_connectivity_ok",
        level: "info",
        message: `Connected to Ollama at ${baseUrl}`,
      });
    }
  } catch (error) {
    const normalized = normalizeOllamaError({ error });
    checks.push({
      code: "ollama_connectivity_failed",
      level: "error",
      message: normalized.errorMessage,
      hint: "Start Ollama and confirm the server is reachable from this machine.",
    });
  }

  const discoveredModels = modelListFromTags(tagsPayload);
  if (discoveredModels.length > 0) {
    checks.push({
      code: "ollama_models_discovered",
      level: "info",
      message: `Discovered ${discoveredModels.length} model(s) in Ollama.`,
    });
  }

  const resolvedModel = resolveModelName(model, discoveredModels);
  if (resolvedModel.mode === "missing") {
    checks.push({
      code: "ollama_model_not_found",
      level: "error",
      message: `Configured model not found in Ollama: ${model}`,
      hint: `Run \`ollama list\` and update adapterConfig.model to an installed model name.`,
    });
  } else if (resolvedModel.mode === "base_match_unique") {
    checks.push({
      code: "ollama_model_base_match_resolved",
      level: "info",
      message: `Configured model "${model}" resolved to installed tag "${resolvedModel.resolved}".`,
    });
  } else if (resolvedModel.mode === "base_match_ambiguous") {
    checks.push({
      code: "ollama_model_base_match_ambiguous",
      level: "warn",
      message: `Configured model "${model}" matched multiple installed tags.`,
      detail: resolvedModel.matches.join(", "),
      hint: `Set adapterConfig.model to an exact tag (for example "${resolvedModel.resolved}").`,
    });
  } else {
    checks.push({
      code: "ollama_model_found",
      level: "info",
      message: `Configured model is available: ${model}`,
    });
  }

  if (checks.some((check) => check.level === "error")) {
    return {
      adapterType: ctx.adapterType,
      status: summarizeStatus(checks),
      checks,
      testedAt: new Date().toISOString(),
    };
  }

  const chatUrl = `${baseUrl}/api/chat`;
  try {
    const probeResponse = await fetchJsonWithTimeout(
      chatUrl,
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
        },
        body: JSON.stringify({
          model: resolvedModel.resolved ?? model,
          stream: false,
          messages: [{ role: "user", content: "Reply with exactly: hello" }],
        }),
      },
      timeoutSec,
    );

    if (!probeResponse.ok) {
      const normalized = normalizeOllamaError({
        error: `Ollama /api/chat probe failed with status ${probeResponse.status}`,
        status: probeResponse.status,
        payload: parseObject(probeResponse.json),
      });
      checks.push({
        code: "ollama_chat_probe_failed",
        level: "error",
        message: normalized.errorMessage,
      });
    } else {
      const parsed = parseOllamaChatResponse(probeResponse.json);
      if (!parsed.ok) {
        checks.push({
          code: "ollama_chat_probe_failed",
          level: "error",
          message: parsed.errorMessage,
        });
      } else {
        const summary = parsed.summary.trim();
        const hasHello = /\bhello\b/i.test(summary);
        checks.push({
          code: hasHello ? "ollama_chat_probe_ok" : "ollama_chat_probe_unexpected_output",
          level: hasHello ? "info" : "warn",
          message: hasHello
            ? "Ollama chat probe succeeded."
            : "Ollama probe responded, but output did not include 'hello'.",
          ...(summary ? { detail: summary.slice(0, 240) } : {}),
        });
      }
    }
  } catch (error) {
    const normalized = normalizeOllamaError({ error });
    checks.push({
      code: "ollama_chat_probe_failed",
      level: "error",
      message: normalized.errorMessage,
    });
  }

  return {
    adapterType: ctx.adapterType,
    status: summarizeStatus(checks),
    checks,
    testedAt: new Date().toISOString(),
  };
}
