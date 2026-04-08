import fs from "node:fs/promises";
import path from "node:path";
import {
  inferOpenAiCompatibleBiller,
  type AdapterExecutionContext,
  type AdapterExecutionResult,
} from "@paperclipai/adapter-utils";
import {
  asBoolean,
  asNumber,
  asString,
  buildPaperclipEnv,
  joinPromptSections,
  parseObject,
  renderPaperclipWakePrompt,
  renderTemplate,
  stringifyPaperclipWakePayload,
} from "@paperclipai/adapter-utils/server-utils";
import {
  DEFAULT_OLLAMA_LOCAL_BASE_URL,
  DEFAULT_OLLAMA_LOCAL_MODEL,
  DEFAULT_OLLAMA_LOCAL_TIMEOUT_SEC,
} from "../index.js";
import { normalizeOllamaError, parseOllamaChatResponse } from "./parse.js";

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
): { resolved: string; mode: "exact" | "base_match" | "fallback" } {
  if (installedModels.includes(configuredModel)) {
    return { resolved: configuredModel, mode: "exact" };
  }
  const prefixMatches = installedModels.filter((name) => name.startsWith(`${configuredModel}:`));
  if (prefixMatches.length > 0) {
    return { resolved: prefixMatches[0], mode: "base_match" };
  }
  return { resolved: configuredModel, mode: "fallback" };
}

function parseModelProvider(model: string | null): string | null {
  if (!model) return "ollama";
  if (model.includes("/")) {
    const provider = model.slice(0, model.indexOf("/")).trim();
    return provider || "ollama";
  }
  return "ollama";
}

function firstNonEmptyLine(text: string): string {
  return (
    text
      .split(/\r?\n/)
      .map((line) => line.trim())
      .find(Boolean) ?? ""
  );
}

export async function execute(ctx: AdapterExecutionContext): Promise<AdapterExecutionResult> {
  const { runId, agent, runtime, config, context, onMeta } = ctx;

  const baseUrl = sanitizeBaseUrl(asString(config.baseUrl, DEFAULT_OLLAMA_LOCAL_BASE_URL));
  const model = asString(config.model, DEFAULT_OLLAMA_LOCAL_MODEL).trim() || DEFAULT_OLLAMA_LOCAL_MODEL;
  // Follow Paperclip convention: timeoutSec=0 means "no timeout".
  const timeoutSec = asNumber(config.timeoutSec, DEFAULT_OLLAMA_LOCAL_TIMEOUT_SEC);
  const numCtx = asNumber(config.numCtx, 0);
  const temperature = asNumber(config.temperature, Number.NaN);
  const keepAlive = asString(config.keepAlive, "").trim();
  const configuredStream = asBoolean(config.stream, false);
  let effectiveModel = model;

  const promptTemplate = asString(
    config.promptTemplate,
    "You are agent {{agent.id}} ({{agent.name}}). Continue your Paperclip work.",
  );
  const bootstrapPromptTemplate = asString(config.bootstrapPromptTemplate, "");

  const workspaceContext = parseObject(context.paperclipWorkspace);
  const workspaceCwd = asString(workspaceContext.cwd, "").trim();
  const configuredCwd = asString(config.cwd, "").trim();
  const cwd = workspaceCwd || configuredCwd || process.cwd();

  const envConfig = parseObject(config.env);
  const env: Record<string, string> = { ...buildPaperclipEnv(agent) };
  for (const [key, value] of Object.entries(envConfig)) {
    if (typeof value === "string") env[key] = value;
  }

  env.PAPERCLIP_RUN_ID = runId;
  const wakePayloadJson = stringifyPaperclipWakePayload(context.paperclipWake);
  if (wakePayloadJson) env.PAPERCLIP_WAKE_PAYLOAD_JSON = wakePayloadJson;

  const instructionsFilePath = asString(config.instructionsFilePath, "").trim();
  const resolvedInstructionsFilePath = instructionsFilePath ? path.resolve(cwd, instructionsFilePath) : "";
  let instructionsPrefix = "";
  if (resolvedInstructionsFilePath) {
    try {
      const instructionsContents = await fs.readFile(resolvedInstructionsFilePath, "utf8");
      instructionsPrefix =
        `${instructionsContents}\n\n` +
        `The above agent instructions were loaded from ${resolvedInstructionsFilePath}.`;
    } catch {
      // Missing or unreadable file should not hard-fail runs.
    }
  }

  const templateData = {
    agentId: agent.id,
    companyId: agent.companyId,
    runId,
    company: { id: agent.companyId },
    agent,
    run: { id: runId, source: "on_demand" },
    context,
  };

  const renderedBootstrapPrompt =
    !runtime.sessionId && bootstrapPromptTemplate.trim().length > 0
      ? renderTemplate(bootstrapPromptTemplate, templateData).trim()
      : "";

  const wakePrompt = renderPaperclipWakePrompt(context.paperclipWake, {
    resumedSession: false,
  });
  const sessionHandoffNote = asString(context.paperclipSessionHandoffMarkdown, "").trim();
  const renderedPrompt = renderTemplate(promptTemplate, templateData).trim();

  const userPrompt = joinPromptSections([wakePrompt, sessionHandoffNote, renderedPrompt]);
  const systemPrompt = joinPromptSections([instructionsPrefix, renderedBootstrapPrompt]);

  const options: Record<string, unknown> = {};
  if (numCtx > 0) options.num_ctx = numCtx;
  if (Number.isFinite(temperature)) options.temperature = temperature;

  const body: Record<string, unknown> = {
    model: effectiveModel,
    stream: false,
    messages: [
      ...(systemPrompt
        ? ([
            {
              role: "system",
              content: systemPrompt,
            },
          ] as Array<{ role: "system"; content: string }>)
        : []),
      {
        role: "user",
        content: userPrompt,
      },
    ],
    ...(Object.keys(options).length > 0 ? { options } : {}),
    ...(keepAlive ? { keep_alive: keepAlive } : {}),
  };

  try {
    try {
      const tags = await fetchJsonWithTimeout(
        `${baseUrl}/api/tags`,
        {
          method: "GET",
          headers: { accept: "application/json" },
        },
        timeoutSec > 0 ? Math.max(5, Math.min(timeoutSec, 20)) : 20,
      );
      if (tags.ok) {
        const installedModels = modelListFromTags(tags.json);
        const resolved = resolveModelName(model, installedModels);
        effectiveModel = resolved.resolved;
        body.model = effectiveModel;
      }
    } catch {
      // Best effort only. If tags discovery fails, execute with configured model.
    }

    if (onMeta) {
      const commandNotes: string[] = [];
      if (configuredStream) {
        commandNotes.push("stream=true requested, but MVP forces stream=false for non-streaming execution.");
      }
      if (effectiveModel !== model) {
        commandNotes.push(`Resolved model "${model}" to installed tag "${effectiveModel}".`);
      }
      await onMeta({
        adapterType: "ollama_local",
        command: `${baseUrl}/api/chat`,
        cwd,
        commandArgs: ["POST", "/api/chat"],
        commandNotes,
        prompt: userPrompt,
        promptMetrics: {
          promptChars: userPrompt.length,
          systemPromptChars: systemPrompt.length,
          instructionsChars: instructionsPrefix.length,
          bootstrapPromptChars: renderedBootstrapPrompt.length,
          wakePromptChars: wakePrompt.length,
        },
        context,
      });
    }

    const response = await fetchJsonWithTimeout(
      `${baseUrl}/api/chat`,
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
        },
        body: JSON.stringify(body),
      },
      timeoutSec,
    );

    const payloadRecord = parseObject(response.json);
    if (!response.ok) {
      const normalized = normalizeOllamaError({
        error: asString(payloadRecord.error, "") || `Ollama request failed with status ${response.status}`,
        status: response.status,
        payload: payloadRecord,
      });
      return {
        exitCode: 1,
        signal: null,
        timedOut: normalized.errorCode === "TIMEOUT",
        errorCode: normalized.errorCode,
        errorMessage: normalized.errorMessage,
        resultJson: {
          status: response.status,
          response: payloadRecord,
        },
      };
    }

    const parsed = parseOllamaChatResponse(payloadRecord);
    if (!parsed.ok) {
      return {
        exitCode: 1,
        signal: null,
        timedOut: parsed.errorCode === "TIMEOUT",
        errorCode: parsed.errorCode,
        errorMessage: parsed.errorMessage,
        resultJson: {
          response: parsed.raw,
        },
      };
    }

    const modelId = parsed.model ?? effectiveModel;
    return {
      exitCode: 0,
      signal: null,
      timedOut: false,
      usage: parsed.usage,
      provider: parseModelProvider(modelId),
      biller: inferOpenAiCompatibleBiller(env, null) ?? "ollama",
      model: modelId,
      billingType: "unknown",
      costUsd: null,
      summary: parsed.summary,
      resultJson: {
        response: parsed.raw,
        timingsMs: parsed.timingsMs,
      },
    };
  } catch (error) {
    const normalized = normalizeOllamaError({ error });
    const fallbackMessage = firstNonEmptyLine(normalized.errorMessage) || "Ollama execution failed.";
    return {
      exitCode: 1,
      signal: null,
      timedOut: normalized.errorCode === "TIMEOUT",
      errorCode: normalized.errorCode,
      errorMessage: fallbackMessage,
      resultJson: null,
    };
  }
}
