/**
 * HCrabChatClient — a dependency-free TypeScript helper for Chrome extensions
 * (Manifest V3 background/service worker or content script) that talks to the
 * Next.js backend endpoint `POST /api/chat`.
 *
 * The extension never calls the Neural H-CRAB daemon or an LLM provider
 * directly: the backend owns that. This client only speaks one HTTP contract,
 * so it works the same from a service worker, a popup, or a content script.
 *
 * Wire contract (see `app/api/chat/route.ts`)
 * ------------------------------------------
 * Request  : `{ session_id: string; message: string; query?: string }`
 * Success  : `{ session_id: string; reply: string; context_tokens: number;
 *               max_context_tokens: number; token_ledger: number }`
 * Failure  : `{ error: string; message: string; details?: unknown }`
 *            with `error` in `invalid_json | invalid_request |
 *            memory_validation_error | memory_error | memory_unavailable |
 *            llm_not_configured | llm_error | llm_empty_reply`.
 *
 * Field names here deliberately mirror the wire format (`session_id`,
 * `context_tokens`, ...) to stay consistent with the sibling client at
 * `app/api/chat/hcrab_client.ts`.
 *
 * MV3 notes
 * ---------
 * * `localStorage` is unavailable in an extension service worker, so the
 *   default session store prefers `chrome.storage.local` and only falls back to
 *   `localStorage` (content scripts on a page) and finally an in-memory map.
 * * Add the backend origin to `host_permissions`, e.g.
 *   `"host_permissions": ["http://localhost:3000/*"]`.
 *
 * Usage (background service worker)
 * ---------------------------------
 * ```ts
 * import { HCrabChatClient, HCrabChatError } from "./hcrabChatClient";
 *
 * const chat = new HCrabChatClient({ apiBaseUrl: "http://localhost:3000" });
 *
 * chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
 *   if (msg?.type !== "chat") return;
 *   (async () => {
 *     try {
 *       // Turn 1 — no session id passed: one is created and persisted for you.
 *       const first = await chat.sendChatMessage({ message: msg.text });
 *
 *       // Turn 2 — reuse the id returned by the backend (equals the persisted one),
 *       // so the second turn is grounded in memory ingested after turn 1.
 *       const second = await chat.sendChatMessage({
 *         message: "And where does she work?",
 *         sessionId: first.session_id,
 *       });
 *
 *       sendResponse({ ok: true, reply: second.reply, sessionId: second.session_id });
 *     } catch (err) {
 *       const e = err as HCrabChatError;
 *       // Clear, non-crashing status text for the UI.
 *       sendResponse({ ok: false, status: e.status, code: e.code, message: e.userMessage });
 *     }
 *   })();
 *   return true; // keep the message channel open for the async reply
 * });
 *
 * // Start a fresh conversation at any time:
 * // await chat.resetSessionId();
 * ```
 */

// --------------------------------------------------------------------------- //
// Configuration
// --------------------------------------------------------------------------- //
export interface HCrabChatConfig {
  /** Backend origin, e.g. `http://localhost:3000` or a deployed domain. */
  apiBaseUrl?: string;
  /** Per-request timeout in milliseconds (default 30000). */
  timeoutMs?: number;
  /** Injectable fetch implementation (defaults to the global `fetch`). */
  fetchImpl?: typeof fetch;
  /** Pluggable persistence for the session id (defaults to an MV3-aware store). */
  storage?: SessionStore;
  /** Storage key that holds this flow's session id (default `hcrab:chat:session_id`). */
  sessionKey?: string;
  /** Prefix for generated session ids (default `ext`). */
  sessionPrefix?: string;
}

/** Persistence seam so the same client works in tests and any extension surface. */
export interface SessionStore {
  get(key: string): Promise<string | null>;
  set(key: string, value: string): Promise<void>;
  remove(key: string): Promise<void>;
}

const DEFAULT_API_BASE_URL = "http://localhost:3000";
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_SESSION_KEY = "hcrab:chat:session_id";
const DEFAULT_SESSION_PREFIX = "ext";

/** The daemon/backend only accepts ids matching this shape (1–64 chars). */
export const SESSION_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

export function isValidSessionId(id: unknown): id is string {
  return typeof id === "string" && SESSION_ID_RE.test(id);
}

// --------------------------------------------------------------------------- //
// Errors
// --------------------------------------------------------------------------- //
export type HCrabChatErrorCode =
  | "invalid_json"
  | "invalid_request"
  | "memory_validation_error"
  | "memory_error"
  | "memory_unavailable"
  | "llm_not_configured"
  | "llm_error"
  | "llm_empty_reply"
  | "timeout"
  | "network_error"
  | "invalid_response"
  | "http_error";

const USER_MESSAGES: Record<HCrabChatErrorCode, string> = {
  invalid_json: "The request could not be sent (invalid payload).",
  invalid_request: "The message was rejected. Please check it and try again.",
  memory_validation_error: "Memory rejected the request payload.",
  memory_error: "The memory backend returned an error. Please retry.",
  memory_unavailable: "Memory service is unavailable. Is the H-CRAB daemon running?",
  llm_not_configured: "No language model is configured on the server yet.",
  llm_error: "The language model failed to answer. Please retry.",
  llm_empty_reply: "The language model returned an empty reply. Please retry.",
  timeout: "The request timed out. Please retry.",
  network_error: "Could not reach the H-CRAB backend. Check the connection and API base URL.",
  invalid_response: "The backend returned an unexpected response.",
  http_error: "The request failed. Please retry.",
};

/** Raised for every client-side failure, carrying a machine-readable `code`. */
export class HCrabChatError extends Error {
  readonly code: HCrabChatErrorCode;
  readonly status?: number;
  readonly details?: unknown;

  constructor(
    message: string,
    options: { code: HCrabChatErrorCode; status?: number; details?: unknown; cause?: unknown },
  ) {
    super(message, { cause: options.cause });
    this.name = "HCrabChatError";
    this.code = options.code;
    this.status = options.status;
    this.details = options.details;
  }

  /** The backend rejected the payload (HTTP 422 / `memory_validation_error`). */
  get isValidationError(): boolean {
    return this.code === "memory_validation_error" || this.status === 422;
  }

  /** The daemon/backend could not be reached (or timed out). */
  get isUnreachable(): boolean {
    return this.code === "memory_unavailable" || this.code === "network_error" || this.code === "timeout";
  }

  /** The server has no LLM wired up (HTTP 501). */
  get isNotConfigured(): boolean {
    return this.code === "llm_not_configured";
  }

  /** Worth retrying: transient network issues or any 5xx. */
  get retryable(): boolean {
    return this.status === undefined || this.status >= 500;
  }

  /** Ready-to-display text for popups/toasts/badges. */
  get userMessage(): string {
    return USER_MESSAGES[this.code] ?? this.message;
  }
}

// --------------------------------------------------------------------------- //
// Response types
// --------------------------------------------------------------------------- //
export interface ChatResponse {
  session_id: string;
  reply: string;
  context_tokens?: number;
  max_context_tokens?: number;
  token_ledger?: number;
}

export interface SendChatMessageParams {
  message: string;
  /** Optional retrieval query when it should differ from `message`. */
  query?: string;
  /** Override the persisted session id for this call. */
  sessionId?: string;
}

// --------------------------------------------------------------------------- //
// Default (MV3-aware) session store
// --------------------------------------------------------------------------- //
interface ChromeStorageArea {
  get(keys: string | string[] | null, callback: (items: Record<string, unknown>) => void): void;
  set(items: Record<string, unknown>, callback?: () => void): void;
  remove(keys: string | string[], callback?: () => void): void;
}
interface ChromeLike {
  storage?: { local?: ChromeStorageArea };
}

function getChromeStorage(): ChromeStorageArea | undefined {
  const g = globalThis as { chrome?: ChromeLike };
  return g.chrome?.storage?.local;
}

function getLocalStorage(): Storage | undefined {
  try {
    return (globalThis as { localStorage?: Storage }).localStorage;
  } catch {
    return undefined; // access can throw in sandboxed contexts
  }
}

export function createMemorySessionStore(): SessionStore {
  const map = new Map<string, string>();
  return {
    async get(key) {
      return map.has(key) ? (map.get(key) as string) : null;
    },
    async set(key, value) {
      map.set(key, value);
    },
    async remove(key) {
      map.delete(key);
    },
  };
}

/** Prefers `chrome.storage.local` (MV3), then `localStorage`, then memory. */
export function createDefaultSessionStore(): SessionStore {
  const chromeStore = getChromeStorage();
  if (chromeStore) {
    return {
      get: (key) =>
        new Promise((resolve) => chromeStore.get(key, (items) => resolve((items?.[key] as string) ?? null))),
      set: (key, value) => new Promise((resolve) => chromeStore.set({ [key]: value }, () => resolve())),
      remove: (key) => new Promise((resolve) => chromeStore.remove(key, () => resolve())),
    };
  }

  const ls = getLocalStorage();
  if (ls) {
    return {
      async get(key) {
        return ls.getItem(key);
      },
      async set(key, value) {
        ls.setItem(key, value);
      },
      async remove(key) {
        ls.removeItem(key);
      },
    };
  }

  return createMemorySessionStore();
}

// --------------------------------------------------------------------------- //
// Client
// --------------------------------------------------------------------------- //
function randomSuffix(): string {
  const g = globalThis as { crypto?: { randomUUID?: () => string } };
  const uuid = g.crypto?.randomUUID?.();
  if (uuid) return uuid;
  // Fallback for environments without crypto.randomUUID.
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export class HCrabChatClient {
  readonly apiBaseUrl: string;
  readonly timeoutMs: number;
  readonly sessionKey: string;
  readonly sessionPrefix: string;
  private readonly fetchImpl: typeof fetch;
  private readonly store: SessionStore;

  constructor(config: HCrabChatConfig = {}) {
    const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env;
    const base =
      config.apiBaseUrl ??
      env?.HCRAB_CHAT_API_BASE_URL ??
      env?.NEXT_PUBLIC_API_BASE_URL ??
      DEFAULT_API_BASE_URL;

    this.apiBaseUrl = base.replace(/\/+$/, "");
    this.timeoutMs = config.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.sessionKey = config.sessionKey ?? DEFAULT_SESSION_KEY;
    this.sessionPrefix = config.sessionPrefix ?? DEFAULT_SESSION_PREFIX;

    const fetchFn = config.fetchImpl ?? (globalThis.fetch as typeof fetch | undefined);
    if (!fetchFn) {
      throw new HCrabChatError("global `fetch` is unavailable; pass `fetchImpl` explicitly.", {
        code: "network_error",
      });
    }
    this.fetchImpl = fetchFn;
    this.store = config.storage ?? createDefaultSessionStore();
  }

  // ------------------------------------------------------------------ //
  // Session id management
  // ------------------------------------------------------------------ //
  /** Build a fresh backend-safe session id (does not persist it). */
  createSessionId(): string {
    const safePrefix = this.sessionPrefix.replace(/[^A-Za-z0-9_.-]/g, "-").replace(/^[^A-Za-z0-9]+/, "") || "s";
    const id = `${safePrefix}-${randomSuffix()}`;
    return id.length > 64 ? id.slice(0, 64) : id;
  }

  /** Read the persisted session id, or `null` if there is none. */
  async getSessionId(): Promise<string | null> {
    const stored = await this.store.get(this.sessionKey);
    return isValidSessionId(stored) ? stored : null;
  }

  /** Return the persisted id, creating + persisting one on first use. */
  async getOrCreateSessionId(): Promise<string> {
    const existing = await this.getSessionId();
    if (existing) return existing;
    const id = this.createSessionId();
    await this.store.set(this.sessionKey, id);
    return id;
  }

  /** Persist a specific session id (validated) and return it. */
  async setSessionId(id: string): Promise<string> {
    if (!isValidSessionId(id)) {
      throw new HCrabChatError(
        "Invalid session id: must be 1–64 chars of A–Z a–z 0–9 _ . - and start alphanumeric.",
        { code: "invalid_request", status: 400, details: { field: "session_id" } },
      );
    }
    await this.store.set(this.sessionKey, id);
    return id;
  }

  /** Create, persist and return a brand-new session id (starts a fresh thread). */
  async resetSessionId(): Promise<string> {
    const id = this.createSessionId();
    await this.store.set(this.sessionKey, id);
    return id;
  }

  /** Forget the persisted session id entirely. */
  async clearSessionId(): Promise<void> {
    await this.store.remove(this.sessionKey);
  }

  // ------------------------------------------------------------------ //
  // Chat
  // ------------------------------------------------------------------ //
  /**
   * POST one turn to `${apiBaseUrl}/api/chat`.
   *
   * The backend compiles grounded memory, calls the LLM, and ingests the turn
   * before replying — so passing `sessionId` from a previous turn keeps the
   * conversation grounded in what was learned earlier.
   */
  async sendChatMessage(params: SendChatMessageParams): Promise<ChatResponse> {
    const { message, query } = params;

    if (typeof message !== "string" || message.trim() === "") {
      throw new HCrabChatError("`message` must be a non-empty string.", {
        code: "invalid_request",
        status: 400,
        details: { field: "message" },
      });
    }
    if (query !== undefined && (typeof query !== "string" || query.trim() === "")) {
      throw new HCrabChatError("`query` must be a non-empty string when provided.", {
        code: "invalid_request",
        status: 400,
        details: { field: "query" },
      });
    }

    const sessionId = params.sessionId ?? (await this.getOrCreateSessionId());
    if (!isValidSessionId(sessionId)) {
      throw new HCrabChatError(
        "Invalid session id: must be 1–64 chars of A–Z a–z 0–9 _ . - and start alphanumeric.",
        { code: "invalid_request", status: 400, details: { field: "session_id" } },
      );
    }

    const body: { session_id: string; message: string; query?: string } = {
      session_id: sessionId,
      message,
    };
    if (query !== undefined) body.query = query;

    const res = await this.request("/api/chat", body);
    const payload = (await this.safeJson(res)) as Partial<ChatResponse> | undefined;

    if (!payload || typeof payload.reply !== "string" || payload.reply.trim() === "") {
      throw new HCrabChatError("Backend response is missing a `reply` field.", {
        code: "invalid_response",
        status: res.status,
      });
    }

    return {
      session_id: typeof payload.session_id === "string" ? payload.session_id : sessionId,
      reply: payload.reply,
      context_tokens: payload.context_tokens,
      max_context_tokens: payload.max_context_tokens,
      token_ledger: payload.token_ledger,
    };
  }

  // ------------------------------------------------------------------ //
  // Internals
  // ------------------------------------------------------------------ //
  private async request(path: string, body: unknown): Promise<Response> {
    const url = `${this.apiBaseUrl}${path}`;
    let res: Response;
    try {
      res = await this.fetchImpl(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      const name = (err as { name?: string })?.name;
      if (name === "TimeoutError" || name === "AbortError") {
        throw new HCrabChatError(`POST ${path} timed out after ${this.timeoutMs}ms`, {
          code: "timeout",
          cause: err,
        });
      }
      const msg = err instanceof Error ? err.message : String(err);
      throw new HCrabChatError(`Could not reach ${this.apiBaseUrl}${path}: ${msg}`, {
        code: "network_error",
        cause: err,
      });
    }

    if (!res.ok) throw await this.toError(res, path);
    return res;
  }

  private async toError(res: Response, path: string): Promise<HCrabChatError> {
    const payload = (await this.safeJson(res)) as
      | { error?: unknown; message?: unknown; details?: unknown }
      | undefined;

    const code = (
      typeof payload?.error === "string" ? payload.error : defaultCodeForStatus(res.status)
    ) as HCrabChatErrorCode;
    const message =
      typeof payload?.message === "string" && payload.message
        ? payload.message
        : `POST ${path} failed (${res.status} ${res.statusText})`;

    return new HCrabChatError(message, {
      code: code in USER_MESSAGES ? code : defaultCodeForStatus(res.status),
      status: res.status,
      details: payload?.details,
    });
  }

  private async safeJson(res: Response): Promise<unknown> {
    const text = await res.text().catch(() => "");
    if (!text) return undefined;
    try {
      return JSON.parse(text);
    } catch {
      return undefined;
    }
  }
}

function defaultCodeForStatus(status: number): HCrabChatErrorCode {
  switch (status) {
    case 400:
      return "invalid_request";
    case 422:
      return "memory_validation_error";
    case 501:
      return "llm_not_configured";
    case 502:
      return "llm_error";
    case 503:
      return "memory_unavailable";
    default:
      return "http_error";
  }
}

export default HCrabChatClient;
