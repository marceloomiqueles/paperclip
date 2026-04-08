export const type = "ollama_local";
export const label = "Ollama (local)";

export const DEFAULT_OLLAMA_LOCAL_BASE_URL = "http://127.0.0.1:11434";
export const DEFAULT_OLLAMA_LOCAL_MODEL = "qwen3:8b";
export const DEFAULT_OLLAMA_LOCAL_NUM_CTX = 8192;
export const DEFAULT_OLLAMA_LOCAL_TEMPERATURE = 0.2;
export const DEFAULT_OLLAMA_LOCAL_TIMEOUT_SEC = 300;

export const models: Array<{ id: string; label: string }> = [
  { id: DEFAULT_OLLAMA_LOCAL_MODEL, label: DEFAULT_OLLAMA_LOCAL_MODEL },
  { id: "llama3.2:3b", label: "llama3.2:3b" },
  { id: "qwen3:8b", label: "qwen3:8b" },
  { id: "qwen2.5-coder:7b", label: "qwen2.5-coder:7b" },
  { id: "deepseek-r1:8b", label: "deepseek-r1:8b" },
];

export const agentConfigurationDoc = `# ollama_local agent configuration

Adapter: ollama_local

Use when:
- You want Paperclip to run an agent against a local Ollama HTTP endpoint.
- You want a lightweight built-in adapter with no CLI dependency.

Core fields:
- baseUrl (string, optional): Ollama HTTP base URL. Default: http://127.0.0.1:11434
- model (string, optional): Ollama model name/tag. Default: qwen3:8b
- numCtx (number, optional): context window passed as options.num_ctx
- temperature (number, optional): temperature passed as options.temperature
- timeoutSec (number, optional): request timeout in seconds (default: 300)
- promptTemplate (string, optional): run prompt template
- bootstrapPromptTemplate (string, optional): prepended setup prompt
- instructionsFilePath (string, optional): markdown instructions file prepended to prompt
- keepAlive (string, optional): keep_alive sent to Ollama (for example "5m")
- stream (boolean, optional): reserved for future streaming support (currently forced off)
- env (object, optional): KEY=VALUE environment variables

Notes:
- This adapter uses Ollama HTTP /api/chat directly.
- Streaming token-by-token is intentionally not part of this MVP.
`;
