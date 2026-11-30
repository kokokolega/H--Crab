/**
 * HCrabClient — a small, typed client for a local Neural H-CRAB daemon.
 *
 * Requirements: global `fetch` + `AbortSignal.timeout` (Node >= 18, Deno, Bun or
 * any modern browser). No runtime dependencies.
 *
 * Base URL resolution order: constructor option -> env `HCRAB_BASE_URL`
 * -> `http://127.0.0.1:8001`.
 *
 * Usage (call `getContext` *before* the LLM, `ingest` *after* its reply):
 *
 * ```ts
 * import { HCrabClient } from "./hcrab_client";
 *
 * const client = new HCrabClient();            // http://127.0.0.1:8001
 * const session_id = "user-42";
 * const userMessage = "Where does Alice live?";
 *
 * // 1. Compile bounded memory + grounding prompt, then ask your LLM.
 * const ctx = await client.getContext({ session_id, user_message: userMessage });
 * const reply = await myLlmChat([
 *   { role: "system", content: `${ctx.system}\n\n${ctx.memory}` },
 *   { role: "user", content: ctx.user },
 * ]);
 *
 * // 2. Persist the turn: the user message updates beliefs, the reply is a
 * //    read-only episodic log entry.
 * await client.ingest({ session_id, user_message: userMessage, assistant_reply: reply });
 * ```
 */

// --------------------------------------------------------------------------- //
// Public types
// --------------------------------------------------------------------------- //
export interface HCrabClientOptions {
  /** Daemon base URL, e.g. `http://127.0.0.1:8001`. */
  baseUrl?: string;
  /** Per-request timeout in milliseconds (default 30000). */
  timeoutMs?: number;
  /** Injectable fetch implementation (defaults to the global `fetch`). */
  fetchImpl?: typeof fetch;
}

export interface HealthResponse {
  status: string;
  backend: string;
  active_sessions: number;
  max_sessions: number;
  default_max_context_tokens: number;
  sessions_dir: string;
}

/** A `packet.entities` entry with the heavy embedding vector removed. */
export interface TrimmedEntity {
  entity_id?: string;
  surface?: string;
  entity_type?: string;
  salience?: number;
  mentions?: number;
  [key: string]: unknown;
}

/** `ContextPacket` payload, stripped of embedding arrays so it stays prompt-friendly. */
export interface TrimmedPacket {
  zone_a_identity: string;
  zone_b_evidence: string;
  zone_c_episodic: string;
  rendered: string;
  token_estimate: number;
  entities: TrimmedEntity[];
  propositions: Record<string, unknown>[];
  constraints: Record<string, unknown>[];
  disputes: Record<string, unknown>[];
  notes: string[];
  provenance: string[];
  [key: string]: unknown;
}

export interface ContextResult {
  session_id: string;
  system: string;
  memory: string;
  user: string;
  prompt: string;
  context_tokens: number;
  max_context_tokens: number;
  token_ledger: number;
  /** Accurate per-request token accounting (item 6 observability). */
  ledger: TokenLedger;
  packet: TrimmedPacket;
}

/**
 * Per-request token accounting. `external_llm_tokens` is pinned to `0` (the
 * engine's zero-external-LLM invariant); the remaining counts are real
 * measurements rather than placeholder zeros.
 */
export interface TokenLedger {
  external_llm_tokens: number;
  memory_tokens?: number;
  system_tokens?: number;
  prompt_tokens?: number;
  zones?: { a: number; b: number; c: number };
  max_context_tokens?: number;
  budget_remaining?: number;
  [key: string]: unknown;
}

/** Outcome of perceiving a single ingested turn (server `TurnResult`). */
export interface TurnResult {
  turn_id: string;
  text: string;
  speaker: string;
  acts: Record<string, unknown>[];
  propositions: Record<string, unknown>[];
  entities: Record<string, unknown>[];
  edges: Record<string, unknown>[];
  conflicts: Record<string, unknown>[];
  llm_tokens: number;
  notes: string[];
  [key: string]: unknown;
}

export interface IngestResult {
  session_id: string;
  user: TurnResult;
  assistant: TurnResult | null;
  token_ledger: number;
  /** Accurate per-request token accounting (item 6 observability). */
  ledger: TokenLedger;
}

export interface IngestParams {
  session_id: string;
  /** User turn — mutates belief state. */
  user_message: string;
  /** Assistant reply — read-only episodic log, never overwrites user facts. */
  assistant_reply: string;
}

export interface GetContextParams {
  session_id: string;
  /** The user's message; also the default retrieval query. */
  user_message: string;
  /** Optional retrieval query if it should differ from `user_message`. */
  query?: string;
}

/** One atomic claim extracted from a generated answer (verifier output). */
export interface VerificationClaim {
  claim?: string;
  supported?: boolean;
  score?: number;
  method?: string;
  reason?: string;
  [key: string]: unknown;
}

/** Post-generation claim-verification report (item 5). */
export interface VerificationReport {
  /** `"ok"` when every claim was supported, else `"flagged"`. */
  status: string;
  supported: number;
  unsupported: number;
  total: number;
  flags: string[];
  claims: VerificationClaim[];
  [key: string]: unknown;
}

export interface VerifyParams {
  session_id: string;
  /** The user message the reply answers (drives evidence retrieval). */
  user_message: string;
  /** The generated answer to verify. */
  reply: string;
}

export interface VerifyResult {
  session_id: string;
  verification: VerificationReport;
  /** The reply annotated with a `[verification]` note when claims are unsupported. */
  guarded_reply: string;
  context_tokens: number;
  max_context_tokens: number;
  token_ledger: number;
  ledger: TokenLedger;
}

/** One structured request trace row (item 6 observability). */
export interface TraceRecord {
  trace_id?: string;
  ts?: number;
  kind?: string;
  session?: string;
  payload?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface TracesParams {
  session_id: string;
  /** Maximum number of most-recent traces to return (default 20). */
  limit?: number;
}

export interface TracesResult {
  session_id: string;
  traces: TraceRecord[];
}

// --------------------------------------------------------------------------- //
// Errors
// --------------------------------------------------------------------------- //
export class HCrabError extends Error {
  readonly status?: number;
  readonly detail?: unknown;

  constructor(message: string, options: { status?: number; detail?: unknown; cause?: unknown } = {}) {
    super(message, { cause: options.cause });
    this.name = "HCrabError";
    this.status = options.status;
    this.detail = options.detail;
  }

  /** True when the daemon rejected the request body (HTTP 422). */
  get isValidationError(): boolean {
    return this.status === 422;
  }
}

function formatDetail(detail: unknown): string {
  if (detail == null) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    // FastAPI 422: [{ loc: ["body", "session_id"], msg: "...", type: "..." }, ...]
    return detail
      .map((item) => {
        const loc = Array.isArray((item as { loc?: unknown }).loc)
          ? ((item as { loc: unknown[] }).loc.join("."))
          : "";
        const msg = (item as { msg?: unknown }).msg ?? JSON.stringify(item);
        return loc ? `${loc}: ${String(msg)}` : String(msg);
      })
      .join("; ");
  }
  return JSON.stringify(detail);
}

// --------------------------------------------------------------------------- //
// Client
// --------------------------------------------------------------------------- //
const DEFAULT_BASE_URL = "http://127.0.0.1:8001";
const DEFAULT_TIMEOUT_MS = 30_000;

export class HCrabClient {
  readonly baseUrl: string;
  readonly timeoutMs: number;
  private readonly fetchImpl: typeof fetch;

  constructor(options: HCrabClientOptions = {}) {
    const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env;
    this.baseUrl = (options.baseUrl ?? env?.HCRAB_BASE_URL ?? DEFAULT_BASE_URL).replace(/\/+$/, "");
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    const fetchFn = options.fetchImpl ?? (globalThis.fetch as typeof fetch | undefined);
    if (!fetchFn) {
      throw new HCrabError("global `fetch` is unavailable; pass `fetchImpl` explicitly");
    }
    this.fetchImpl = fetchFn;
  }

  /** GET `/health` — liveness + backend/registry stats. */
  async health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health");
  }

  /** POST `/ingest` — record a (user, assistant) turn for a session. */
  async ingest(params: IngestParams): Promise<IngestResult> {
    return this.request<IngestResult>("POST", "/ingest", {
      session_id: params.session_id,
      user_message: params.user_message,
      assistant_reply: params.assistant_reply,
    });
  }

  /**
   * POST `/context` — compile a bounded, grounded prompt for a user message.
   *
   * When `query` is supplied it is used as the retrieval query while
   * `user_message` is still what the server echoes back as `user`.
   */
  async getContext(params: GetContextParams): Promise<ContextResult> {
    const raw = await this.request<ContextResult & { packet: Record<string, unknown> }>(
      "POST",
      "/context",
      { session_id: params.session_id, user_message: params.query ?? params.user_message },
    );
    return { ...raw, packet: trimPacket(raw.packet as TrimmedPacket) };
  }

  /**
   * POST `/verify` — check a generated answer's claims against the memory
   * evidence retrieved for `user_message` (item 5). Returns the report plus a
   * `guarded_reply` annotated when unsupported claims were found.
   */
  async verify(params: VerifyParams): Promise<VerifyResult> {
    return this.request<VerifyResult>("POST", "/verify", {
      session_id: params.session_id,
      user_message: params.user_message,
      reply: params.reply,
    });
  }

  /** GET `/traces` — recent structured request traces for a session (item 6). */
  async traces(params: TracesParams): Promise<TracesResult> {
    const limit = params.limit ?? 20;
    const qs = `?session_id=${encodeURIComponent(params.session_id)}&limit=${encodeURIComponent(String(limit))}`;
    return this.request<TracesResult>("GET", `/traces${qs}`);
  }

  // ------------------------------------------------------------------ //
  private async request<T>(method: "GET" | "POST", path: string, body?: unknown): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const headers: Record<string, string> = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";

    let res: Response;
    try {
      res = await this.fetchImpl(url, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      const name = (err as { name?: string })?.name;
      if (name === "TimeoutError" || name === "AbortError") {
        throw new HCrabError(
          `Neural H-CRAB request timed out after ${this.timeoutMs}ms: ${method} ${path}`,
          { cause: err },
        );
      }
      const msg = err instanceof Error ? err.message : String(err);
      throw new HCrabError(
        `Neural H-CRAB daemon unreachable at ${this.baseUrl} (${method} ${path}): ${msg}`,
        { cause: err },
      );
    }

    const text = await res.text();
    const payload = text ? safeJson(text) : undefined;

    if (!res.ok) {
      const detail = (payload as { detail?: unknown } | undefined)?.detail ?? payload;
      const suffix = formatDetail(detail);
      throw new HCrabError(
        `Neural H-CRAB ${method} ${path} failed (${res.status} ${res.statusText})` +
          (suffix ? `: ${suffix}` : ""),
        { status: res.status, detail },
      );
    }
    return payload as T;
  }
}

// --------------------------------------------------------------------------- //
// Helpers
// --------------------------------------------------------------------------- //
function safeJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/** Drop embedding arrays from entity records so the packet stays lightweight. */
function trimPacket(packet: TrimmedPacket): TrimmedPacket {
  const entities = Array.isArray(packet.entities) ? packet.entities : [];
  return {
    ...packet,
    entities: entities.map(({ embedding: _embedding, ...rest }) => rest as TrimmedEntity),
  };
}

export default HCrabClient;
