/**
 * LLM provider seam for `POST /api/chat`.
 *
 * `generateReply(messages)` performs a real chat-completion call against a
 * hosted provider — OpenAI (`POST /chat/completions`), Anthropic
 * (`POST /messages`) or OpenRouter (`POST /chat/completions`, OpenAI-compatible)
 * — configured entirely through environment variables:
 *
 * | Variable              | Purpose                                                                 | Default                          |
 * | --------------------- | ----------------------------------------------------------------------- | -------------------------------- |
 * | `LLM_PROVIDER`        | `openai` \| `anthropic` \| `openrouter`                                 | auto-detected from the key       |
 * | `LLM_API_KEY`         | provider key (falls back to `OPENAI_API_KEY`/`ANTHROPIC_API_KEY`/`OPENROUTER_API_KEY`) | —        |
 * | `LLM_MODEL`           | model id                                                                | `gpt-4o-mini` / Claude / `openai/gpt-4o-mini` |
 * | `LLM_BASE_URL`        | API base (proxies, Azure, Ollama-compatible gateways)                   | provider default                 |
 * | `LLM_TIMEOUT_MS`      | request timeout                                                         | `60000`                          |
 * | `LLM_MAX_TOKENS`      | max generated tokens                                                    | `512`                            |
 * | `LLM_TEMPERATURE`     | sampling temperature                                                    | provider default                 |
 * | `LLM_REFERER`         | OpenRouter `HTTP-Referer` (fallback `OPENROUTER_REFERER`)               | —                                |
 * | `LLM_TITLE`           | OpenRouter `X-Title` (fallback `OPENROUTER_TITLE`)                      | —                                |
 *
 * No SDK to install: the call uses the global `fetch`. To swap in the official
 * SDK instead, keep this signature and error contract and replace only the
 * provider-mapping helpers (`buildRequest` / `extractText`) — everything
 * upstream in `route.ts` is unchanged.
 *
 * Errors: any provider failure throws {@link LlmError} (`llm_error` / 502,
 * `llm_empty_reply` / 502, or `llm_error` / 504 on timeout). Auth failures
 * (upstream 401/403) additionally carry `details.authHint` — actionable key /
 * account / model diagnostics — so clients and verification logs can explain a
 * bad or revoked key instead of showing a bare status code.
 */

// --------------------------------------------------------------------------- //
// Messages & errors
// --------------------------------------------------------------------------- //
export interface LlmMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export type LlmErrorCode = "llm_error" | "llm_empty_reply" | "llm_not_configured";

/** Typed failure so `POST /api/chat` can map it to a clean HTTP status. */
export class LlmError extends Error {
  readonly code: LlmErrorCode;
  readonly status?: number;
  readonly details?: Record<string, unknown>;

  constructor(
    message: string,
    options: { code: LlmErrorCode; status?: number; details?: Record<string, unknown>; cause?: unknown },
  ) {
    super(message, { cause: options.cause });
    this.name = "LlmError";
    this.code = options.code;
    this.status = options.status;
    this.details = options.details;
  }
}

/** Raised when no provider credentials are available (HTTP 501). */
export class LlmNotConfiguredError extends LlmError {
  constructor(
    message =
      "No LLM provider is configured. Set LLM_API_KEY (or OPENAI_API_KEY / ANTHROPIC_API_KEY / " +
      "OPENROUTER_API_KEY) and optionally LLM_PROVIDER / LLM_MODEL.",
  ) {
    super(message, { code: "llm_not_configured", status: 501 });
    this.name = "LlmNotConfiguredError";
  }
}

// --------------------------------------------------------------------------- //
// Configuration
// --------------------------------------------------------------------------- //
export type LlmProvider = "openai" | "anthropic" | "openrouter";

export interface LlmConfig {
  provider: LlmProvider;
  apiKey: string;
  model: string;
  baseUrl: string;
  timeoutMs: number;
  maxTokens: number;
  temperature?: number;
  /** OpenRouter attribution: sent as `HTTP-Referer` when set. */
  referer?: string;
  /** OpenRouter attribution: sent as `X-Title` when set. */
  title?: string;
}

const PROVIDERS: readonly LlmProvider[] = ["openai", "anthropic", "openrouter"];

function isProvider(value: unknown): value is LlmProvider {
  return typeof value === "string" && (PROVIDERS as readonly string[]).includes(value);
}

const DEFAULT_MODELS: Record<LlmProvider, string> = {
  openai: "gpt-4o-mini",
  anthropic: "claude-3-5-sonnet-latest",
  openrouter: "openai/gpt-4o-mini",
};
const DEFAULT_BASE_URLS: Record<LlmProvider, string> = {
  openai: "https://api.openai.com/v1",
  anthropic: "https://api.anthropic.com/v1",
  openrouter: "https://openrouter.ai/api/v1",
};
const ANTHROPIC_VERSION = "2023-06-01";

function readEnv(): Record<string, string | undefined> {
  return (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env ?? {};
}

/** Resolve provider/key/model/base from the environment (overridable for tests). */
export function resolveConfig(overrides: Partial<LlmConfig> = {}): LlmConfig {
  const env = readEnv();
  const requested = overrides.provider ?? env.LLM_PROVIDER;

  const openaiKey = env.OPENAI_API_KEY;
  const anthropicKey = env.ANTHROPIC_API_KEY;
  const openrouterKey = env.OPENROUTER_API_KEY;
  const provider: LlmProvider = isProvider(requested)
    ? requested
    : anthropicKey && !openaiKey && !openrouterKey
      ? "anthropic"
      : openrouterKey && !openaiKey && !anthropicKey
        ? "openrouter"
        : "openai";

  const apiKey =
    overrides.apiKey ??
    env.LLM_API_KEY ??
    (provider === "anthropic" ? anthropicKey : provider === "openrouter" ? openrouterKey : openaiKey) ??
    "";

  const temperature = overrides.temperature ?? parseNumber(env.LLM_TEMPERATURE);
  const referer = overrides.referer ?? env.OPENROUTER_REFERER ?? env.LLM_REFERER;
  const title = overrides.title ?? env.OPENROUTER_TITLE ?? env.LLM_TITLE;

  return {
    provider,
    apiKey,
    model: overrides.model ?? env.LLM_MODEL ?? DEFAULT_MODELS[provider],
    baseUrl: (overrides.baseUrl ?? env.LLM_BASE_URL ?? DEFAULT_BASE_URLS[provider]).replace(/\/+$/, ""),
    timeoutMs: overrides.timeoutMs ?? parseNumber(env.LLM_TIMEOUT_MS) ?? 60_000,
    maxTokens: overrides.maxTokens ?? parseNumber(env.LLM_MAX_TOKENS) ?? 512,
    ...(temperature !== undefined ? { temperature } : {}),
    ...(referer ? { referer } : {}),
    ...(title ? { title } : {}),
  };
}

function parseNumber(value: string | undefined): number | undefined {
  if (value === undefined || value.trim() === "") return undefined;
  const n = Number(value);
  return Number.isFinite(n) ? n : undefined;
}

// --------------------------------------------------------------------------- //
// Message mapping
// --------------------------------------------------------------------------- //
interface ProviderRequest {
  url: string;
  headers: Record<string, string>;
  body: Record<string, unknown>;
}

/**
 * Map the grounded chat messages onto the provider's wire format.
 *
 * OpenAI keeps the `system` role inline; Anthropic takes the system prompt as a
 * top-level `system` field, so the grounded `system` (rules + MEMORY block) is
 * hoisted out and the remaining user/assistant turns are passed through.
 * OpenRouter is OpenAI-compatible (same `/chat/completions` body) and
 * additionally accepts optional `HTTP-Referer` / `X-Title` attribution headers.
 */
function buildRequest(config: LlmConfig, messages: LlmMessage[]): ProviderRequest {
  const authHeaders: Record<string, string> =
    config.provider === "anthropic"
      ? { "x-api-key": config.apiKey, "anthropic-version": ANTHROPIC_VERSION }
      : { Authorization: `Bearer ${config.apiKey}` };
  const headers: Record<string, string> = { "Content-Type": "application/json", ...authHeaders };

  if (config.provider === "openrouter") {
    if (config.referer) headers["HTTP-Referer"] = config.referer;
    if (config.title) headers["X-Title"] = config.title;
  }

  if (config.provider === "anthropic") {
    const system = messages
      .filter((m) => m.role === "system")
      .map((m) => m.content)
      .join("\n\n");
    const turns = messages
      .filter((m) => m.role !== "system")
      .map((m) => ({ role: m.role, content: m.content }));

    return {
      url: `${config.baseUrl}/messages`,
      headers,
      body: {
        model: config.model,
        max_tokens: config.maxTokens,
        messages: turns,
        ...(system ? { system } : {}),
        ...(config.temperature !== undefined ? { temperature: config.temperature } : {}),
      },
    };
  }

  return {
    url: `${config.baseUrl}/chat/completions`,
    headers,
    body: {
      model: config.model,
      messages: messages.map((m) => ({ role: m.role, content: m.content })),
      max_tokens: config.maxTokens,
      ...(config.temperature !== undefined ? { temperature: config.temperature } : {}),
    },
  };
}

/** Pull the assistant text out of a success payload (both wire formats). */
function extractText(config: LlmConfig, payload: unknown): string {
  const p = payload as Record<string, any> | undefined;
  if (config.provider === "anthropic") {
    const blocks = Array.isArray(p?.content) ? p.content : [];
    return blocks
      .filter((b: any) => b?.type === "text" && typeof b.text === "string")
      .map((b: any) => b.text)
      .join("")
      .trim();
  }
  const content = p?.choices?.[0]?.message?.content;
  return typeof content === "string" ? content.trim() : "";
}

/** Best-effort human-readable message from a provider error payload. */
function extractProviderError(payload: unknown): string | undefined {
  const p = payload as Record<string, any> | undefined;
  const msg = p?.error?.message ?? p?.message ?? p?.error;
  return typeof msg === "string" && msg ? msg : undefined;
}

/**
 * Actionable diagnostics for an upstream 401/403 so key/account problems are
 * obvious from `LlmError.details.authHint` (and the thrown message) instead of
 * a bare "request failed (401)".
 */
export function buildAuthHint(config: LlmConfig, status: number, detail?: string): string {
  const keyVars =
    config.provider === "openrouter"
      ? "OPENROUTER_API_KEY (or LLM_API_KEY)"
      : config.provider === "anthropic"
        ? "ANTHROPIC_API_KEY (or LLM_API_KEY)"
        : "OPENAI_API_KEY (or LLM_API_KEY)";

  const parts = [
    `Authentication failed (HTTP ${status}${detail ? ` — "${detail}"` : ""}).`,
    `Check ${keyVars}: remove any surrounding quotes and leading/trailing whitespace.`,
    "Confirm the key belongs to an active account and has not been revoked or rotated.",
  ];

  if (config.provider === "openrouter") {
    parts.push(
      "OpenRouter keys start with `sk-or-v1-`; a 401 \"User not found.\" usually means the key was " +
        "revoked or is not a valid OpenRouter key.",
    );
    parts.push(
      `Check LLM_MODEL availability: "${config.model}" must be an OpenRouter model id like ` +
        '"vendor/model" that is available to your account.',
    );
  } else {
    parts.push(`Check LLM_MODEL availability: "${config.model}" must be available to your account and API base.`);
  }
  parts.push(`Confirm LLM_BASE_URL is correct for ${config.provider} (currently ${config.baseUrl}).`);

  return parts.join(" ");
}

// --------------------------------------------------------------------------- //
// Public entry point
// --------------------------------------------------------------------------- //
export interface GenerateReplyOptions extends Partial<LlmConfig> {
  /** Injectable fetch (defaults to the global `fetch`). */
  fetchImpl?: typeof fetch;
}

/**
 * Generate the assistant's reply from a grounded message list.
 *
 * Throws {@link LlmError} on provider failure / timeout / empty completion and
 * {@link LlmNotConfiguredError} when no API key is present.
 */
export async function generateReply(
  messages: LlmMessage[],
  options: GenerateReplyOptions = {},
): Promise<string> {
  const config = resolveConfig(options);

  if (!config.apiKey) throw new LlmNotConfiguredError();

  const fetchFn = options.fetchImpl ?? (globalThis.fetch as typeof fetch | undefined);
  if (!fetchFn) {
    throw new LlmError("global `fetch` is unavailable; pass `fetchImpl` explicitly.", {
      code: "llm_error",
      status: 500,
      details: { provider: config.provider },
    });
  }

  const { url, headers, body } = buildRequest(config, messages);

  let res: Response;
  try {
    res = await fetchFn(url, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(config.timeoutMs),
    });
  } catch (err) {
    const name = (err as { name?: string })?.name;
    const base = { provider: config.provider, model: config.model };
    if (name === "TimeoutError" || name === "AbortError") {
      throw new LlmError(
        `${config.provider} request timed out after ${config.timeoutMs}ms`,
        { code: "llm_error", status: 504, details: { ...base, timeoutMs: config.timeoutMs }, cause: err },
      );
    }
    const msg = err instanceof Error ? err.message : String(err);
    throw new LlmError(
      `Could not reach ${config.provider}: ${msg}`,
      { code: "llm_error", status: 502, details: base, cause: err },
    );
  }

  const raw = await res.text().catch(() => "");
  let payload: unknown;
  try {
    payload = raw ? JSON.parse(raw) : undefined;
  } catch {
    payload = raw;
  }

  // Upstream failures are surfaced as a gateway error (502) with the provider's
  // own status preserved in `details` — we never leak a provider 401 as ours.
  // Auth failures (401/403) additionally carry an actionable `authHint`.
  if (!res.ok) {
    const detail = extractProviderError(payload);
    const isAuthError = res.status === 401 || res.status === 403;
    const authHint = isAuthError ? buildAuthHint(config, res.status, detail) : undefined;
    const suffix = detail ? `: ${detail}` : "";
    throw new LlmError(
      `${config.provider} request failed (${res.status} ${res.statusText})${suffix}` +
        (authHint ? `. ${authHint}` : ""),
      {
        code: "llm_error",
        status: 502,
        details: {
          provider: config.provider,
          model: config.model,
          upstreamStatus: res.status,
          upstreamDetail: detail ?? (typeof payload === "string" ? payload.slice(0, 500) : undefined),
          ...(authHint ? { authHint, hint: authHint } : {}),
        },
      },
    );
  }

  const text = extractText(config, payload);
  if (text === "") {
    throw new LlmError(`${config.provider} returned an empty reply`, {
      code: "llm_empty_reply",
      status: 502,
      details: { provider: config.provider, model: config.model },
    });
  }
  return text;
}
