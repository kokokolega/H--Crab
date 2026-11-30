/**
 * Popup UI. It never talks to the backend directly — it forwards messages to
 * the background service worker and renders the structured outcome, including
 * `HCrabChatError.userMessage` for any failure.
 */
import type { TurnOutcome } from "./chatController.js";

// --- minimal ambient chrome typings (avoids a @types/chrome dependency) ----- //
interface ChromeRuntime {
  sendMessage(message: unknown, callback: (response: unknown) => void): void;
  lastError?: { message?: string };
}
declare const chrome: { runtime: ChromeRuntime };

// --- typed message bridge --------------------------------------------------- //
function sendToBackground<T>(message: unknown): Promise<T> {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendMessage(message, (response) => {
      const err = chrome.runtime.lastError;
      if (err) reject(new Error(err.message ?? "Extension messaging failed."));
      else resolve(response as T);
    });
  });
}

// --- DOM helpers ------------------------------------------------------------ //
const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing #${id} element`);
  return el as T;
};

const messagesEl = $("messages");
const sessionEl = $("session");
const inputEl = $<HTMLInputElement>("input");
const composerEl = $<HTMLFormElement>("composer");
const resetEl = $<HTMLButtonElement>("reset");

function append(text: string, cls: "user" | "assistant" | "error", meta?: string): void {
  const bubble = document.createElement("div");
  bubble.className = `bubble ${cls}`;
  bubble.textContent = text;
  if (meta) {
    const small = document.createElement("div");
    small.className = "meta";
    small.textContent = meta;
    bubble.appendChild(small);
  }
  messagesEl.appendChild(bubble);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

async function refreshSession(): Promise<void> {
  try {
    const res = await sendToBackground<{ ok: boolean; session_id: string | null }>({ type: "chat:session" });
    sessionEl.textContent = res.session_id ? `id: ${res.session_id}` : "id: (new on first send)";
  } catch {
    sessionEl.textContent = "";
  }
}

async function runTurn(message: string): Promise<void> {
  inputEl.disabled = true;
  append(message, "user");
  try {
    const outcome = await sendToBackground<TurnOutcome>({ type: "chat:turn", message });
    if (outcome.ok) {
      append(outcome.reply, "assistant", `ctx ${outcome.context_tokens ?? "?"}/${outcome.max_context_tokens ?? "?"}`);
    } else {
      // Clean, non-crashing failure text straight from HCrabChatError.userMessage.
      append(outcome.userMessage, "error", `${outcome.code}${outcome.status ? ` · HTTP ${outcome.status}` : ""}${outcome.retryable ? " · retryable" : ""}`);
    }
  } catch (err) {
    append(err instanceof Error ? err.message : String(err), "error");
  } finally {
    inputEl.disabled = false;
    inputEl.focus();
    await refreshSession();
  }
}

composerEl.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = inputEl.value.trim();
  if (!message) return;
  inputEl.value = "";
  void runTurn(message);
});

resetEl.addEventListener("click", () => {
  void (async () => {
    try {
      const res = await sendToBackground<{ ok: boolean; session_id: string }>({ type: "chat:reset" });
      append("Started a fresh conversation.", "assistant", `id: ${res.session_id}`);
    } catch (err) {
      append(err instanceof Error ? err.message : String(err), "error");
    }
    await refreshSession();
  })();
});

void refreshSession();
