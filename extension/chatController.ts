/**
 * ChatController — chrome-free orchestration layer around {@link HCrabChatClient}.
 *
 * The background service worker and the popup both need the same three things:
 * send a turn, start a fresh conversation, and know the current session id.
 * This module owns that flow so it can be unit-verified without a browser, and
 * so every failure is normalised into a structured {@link TurnErrorState}
 * (`userMessage` / `code` / `status` / `retryable`) — the controller never
 * throws, which keeps UI handlers crash-free.
 */

import { HCrabChatClient, HCrabChatError } from "./hcrabChatClient.js";

export interface TurnSuccess {
  ok: true;
  reply: string;
  session_id: string;
  context_tokens?: number;
  max_context_tokens?: number;
  token_ledger?: number;
}

/** Ready-to-render failure state (mirrors `HCrabChatError`'s public getters). */
export interface TurnErrorState {
  ok: false;
  userMessage: string;
  code: string;
  status?: number;
  retryable: boolean;
}

export type TurnOutcome = TurnSuccess | TurnErrorState;

export interface SendTurnOptions {
  /** Optional retrieval query when it should differ from `message`. */
  query?: string;
  /** Override the persisted session id for this call. */
  sessionId?: string;
}

/** Normalise any thrown value into a displayable failure state. */
export function toTurnErrorState(err: unknown): TurnErrorState {
  if (err instanceof HCrabChatError) {
    return {
      ok: false,
      userMessage: err.userMessage,
      code: err.code,
      status: err.status,
      retryable: err.retryable,
    };
  }
  const message = err instanceof Error ? err.message : String(err);
  return { ok: false, userMessage: message, code: "http_error", retryable: true };
}

export interface ChatController {
  client: HCrabChatClient;
  /** POST one turn; reuses/persists the session id; never throws. */
  sendTurn(message: string, options?: SendTurnOptions): Promise<TurnOutcome>;
  /** Start a fresh conversation and return the new session id. */
  resetSession(): Promise<string>;
  /** The current persisted session id (or `null` before the first turn). */
  getSessionId(): Promise<string | null>;
}

export function createChatController(client: HCrabChatClient = new HCrabChatClient()): ChatController {
  return {
    client,

    async sendTurn(message: string, options: SendTurnOptions = {}): Promise<TurnOutcome> {
      try {
        const res = await client.sendChatMessage({
          message,
          ...(options.query !== undefined ? { query: options.query } : {}),
          ...(options.sessionId !== undefined ? { sessionId: options.sessionId } : {}),
        });
        return {
          ok: true,
          reply: res.reply,
          session_id: res.session_id,
          context_tokens: res.context_tokens,
          max_context_tokens: res.max_context_tokens,
          token_ledger: res.token_ledger,
        };
      } catch (err) {
        return toTurnErrorState(err);
      }
    },

    resetSession(): Promise<string> {
      return client.resetSessionId();
    },

    getSessionId(): Promise<string | null> {
      return client.getSessionId();
    },
  };
}
