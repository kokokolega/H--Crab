/**
 * MV3 background service worker.
 *
 * Wires the chrome-free {@link ChatController} to `chrome.runtime` messages, so
 * any UI surface (popup, options page, content script) can drive the chat while
 * the service worker owns the client and the `chrome.storage.local` session id.
 *
 * Message protocol (UI -> background):
 *   { type: "chat:turn",  message: string, query?: string } -> TurnOutcome
 *   { type: "chat:reset" }                                  -> { ok: true, session_id }
 *   { type: "chat:session" }                                -> { ok: true, session_id }
 */

import { HCrabChatClient } from "./hcrabChatClient.js";
import { createChatController } from "./chatController.js";

/**
 * Backend origin. Must also be listed in `manifest.json` -> `host_permissions`.
 * Point this at your deployed origin in production (e.g. "https://app.example.com").
 */
const API_BASE_URL = "http://localhost:3000";

const controller = createChatController(
  new HCrabChatClient({
    apiBaseUrl: API_BASE_URL,
    // Scoped key/prefix so this flow's session survives reloads and stays
    // distinct from other flows (e.g. a content-script thread).
    sessionKey: "hcrab:chat:popup:session_id",
    sessionPrefix: "popup",
  }),
);

// --- minimal ambient chrome typings (avoids a @types/chrome dependency) ----- //
interface RuntimeMessage {
  type?: string;
  message?: unknown;
  query?: unknown;
}
interface ChromeRuntime {
  onMessage: {
    addListener(
      listener: (
        message: RuntimeMessage,
        sender: unknown,
        sendResponse: (response: unknown) => void,
      ) => boolean | void,
    ): void;
  };
}
declare const chrome: { runtime: ChromeRuntime };

// --- message routing -------------------------------------------------------- //
chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  switch (msg?.type) {
    case "chat:turn": {
      const message = typeof msg.message === "string" ? msg.message : "";
      const options = typeof msg.query === "string" ? { query: msg.query } : undefined;
      void controller.sendTurn(message, options).then(sendResponse);
      return true; // keep the channel open for the async reply
    }
    case "chat:reset": {
      void controller.resetSession().then((session_id) => sendResponse({ ok: true, session_id }));
      return true;
    }
    case "chat:session": {
      void controller.getSessionId().then((session_id) => sendResponse({ ok: true, session_id }));
      return true;
    }
    default:
      return false;
  }
});
