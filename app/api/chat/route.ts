/**
 * `POST /api/chat` — grounded chat/agent endpoint backed by a local Neural
 * H-CRAB daemon.
 *
 * Flow:
 *   1. validate `{ session_id, message, query? }`
 *   2. `client.getContext(...)` -> bounded MEMORY + grounding system prompt
 *   3. `generateReply(...)`   -> your LLM, grounded in active memory
 *   4. `client.ingest(...)`   -> persist the turn (best-effort; never fails the request)
 *
 * The handler uses the Web `Request`/`Response` APIs (no `next/server` import),
 * which App Router route handlers support natively — so this file is also easy
 * to unit-test in isolation.
 */

import {
  HCrabClient,
  HCrabError,
  type ContextResult,
  type TokenLedger,
  type VerificationReport,
} from "./hcrab_client";
import { generateReply, LlmError } from "./llm";

// One shared client; base URL comes from `HCRAB_BASE_URL` or defaults to
// http://127.0.0.1:8001.
const client = new HCrabClient();

// --------------------------------------------------------------------------- //
// Types & helpers
// --------------------------------------------------------------------------- //
interface ValidatedBody {
  session_id: string;
  message: string;
  query?: string;
}

type ValidationResult =
  | { ok: true; value: ValidatedBody }
  | { ok: false; field: string; message: string };

function validate(body: unknown): ValidationResult {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    return { ok: false, field: "body", message: "Request body must be a JSON object." };
  }
  const { session_id, message, query } = body as Record<string, unknown>;

  if (typeof session_id !== "string" || session_id.trim() === "") {
    return { ok: false, field: "session_id", message: "`session_id` must be a non-empty string." };
  }
  if (typeof message !== "string" || message.trim() === "") {
    return { ok: false, field: "message", message: "`message` must be a non-empty string." };
  }

  let queryValue: string | undefined;
  if (query !== undefined) {
    if (typeof query !== "string" || query.trim() === "") {
      return { ok: false, field: "query", message: "`query` must be a non-empty string when provided." };
    }
    queryValue = query;
  }

  return { ok: true, value: { session_id: session_id.trim(), message, query: queryValue } };
}

function jsonError(
  status: number,
  error: string,
  message: string,
  details?: Record<string, unknown>,
): Response {
  return Response.json({ error, message, ...(details ? { details } : {}) }, { status });
}

function describe(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/** Map an `HCrabError` to a clear HTTP status + readable JSON payload. */
function memoryErrorResponse(err: unknown, op: string): Response {
  if (err instanceof HCrabError) {
    if (err.isValidationError) {
      // Daemon rejected the payload (HTTP 422). Surface the field-level detail.
      return jsonError(422, "memory_validation_error", err.message, { op, detail: err.detail });
    }
    if (err.status) {
      return jsonError(err.status, "memory_error", err.message, { op });
    }
    // No HTTP status => the daemon was unreachable or the request timed out.
    return jsonError(503, "memory_unavailable", err.message, { op });
  }
  console.error(`[api/chat] ${op} failed:`, err);
  return jsonError(502, "memory_error", describe(err), { op });
}

// --------------------------------------------------------------------------- //
// Route handler
// --------------------------------------------------------------------------- //
export async function POST(request: Request): Promise<Response> {
  // 1) Parse + validate input.
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return jsonError(400, "invalid_json", "Request body must be valid JSON.");
  }

  const parsed = validate(body);
  if (!parsed.ok) {
    return jsonError(400, "invalid_request", parsed.message, { field: parsed.field });
  }
  const { session_id, message, query } = parsed.value;

  // 2) Compile grounded memory from the bitemporal hypergraph.
  let context: ContextResult;
  try {
    context = await client.getContext({ session_id, user_message: message, query });
  } catch (err) {
    return memoryErrorResponse(err, "getContext");
  }

  // 3) Ask the LLM, grounded in the MEMORY block.
  let reply: string;
  try {
    reply = await generateReply([
      { role: "system", content: `${context.system}\n\n${context.memory}` },
      { role: "user", content: context.user },
    ]);
  } catch (err) {
    if (err instanceof LlmError) {
      // Typed provider failure: `code` is already `llm_error` /
      // `llm_empty_reply` / `llm_not_configured`, and `status` is the HTTP code
      // the helper deemed appropriate (501 no key, 502 provider error, 504 timeout).
      console.error(`[api/chat] generateReply failed (${err.code}): ${err.message}`);
      return jsonError(err.status ?? 502, err.code, err.message, err.details);
    }
    console.error("[api/chat] generateReply failed:", err);
    return jsonError(502, "llm_error", describe(err));
  }

  if (typeof reply !== "string" || reply.trim() === "") {
    return jsonError(502, "llm_empty_reply", "LLM returned an empty reply.");
  }

  // 3b) Post-generation claim verification (item 5). Best-effort: a verifier
  //     failure must never break the response. We verify *before* ingest so the
  //     claims are checked against the exact evidence used for generation.
  let verification: VerificationReport | undefined;
  let guarded_reply: string | undefined;
  let ledger: TokenLedger = context.ledger;
  try {
    const checked = await client.verify({ session_id, user_message: message, reply });
    verification = checked.verification;
    guarded_reply = checked.guarded_reply;
    ledger = checked.ledger;
  } catch (err) {
    console.error("[api/chat] verify failed; response left unguarded:", describe(err));
  }

  // 4) Persist the turn. Ingestion is best-effort: a failure here must never
  //    break an otherwise-successful response.
  try {
    await client.ingest({ session_id, user_message: message, assistant_reply: reply });
  } catch (err) {
    const suffix = err instanceof HCrabError && err.status ? ` (status ${err.status})` : "";
    console.error(`[api/chat] ingest failed; memory not updated${suffix}:`, describe(err));
  }

  return Response.json({
    session_id,
    reply,
    // Surface verification so callers can flag/guard unsupported claims; the
    // delivered `reply` text is left untouched and `guarded_reply` is offered
    // when the caller opts to annotate.
    ...(verification ? { verification, guarded_reply } : {}),
    context_tokens: context.context_tokens,
    max_context_tokens: context.max_context_tokens,
    token_ledger: context.token_ledger,
    ledger,
  });
}
