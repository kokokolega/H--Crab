/**
 * Extension flow verification — exercises `extension/chatController.ts`
 * (the chrome-free core behind the MV3 background worker) against the *real*
 * `POST /api/chat` route handler and the live H-CRAB daemon.
 *
 * Covers the manual checklist:
 *   (a) Turn 1 -> Turn 2 memory recall, reusing one persisted session id
 *   (b) session reset starts a fresh conversation id
 *   (c) backend / daemon / provider errors surface via userMessage (no crash)
 *
 * Environment
 * -----------
 *   HCRAB_BASE_URL   H-CRAB daemon base (default http://127.0.0.1:8001)
 *   LLM_API_KEY | OPENAI_API_KEY | ANTHROPIC_API_KEY | OPENROUTER_API_KEY
 *                    when set (or USE_REAL_LLM truthy) the real provider is
 *                    called; otherwise a deterministic memory-grounded stub is
 *                    used and scenario (a) asserts on the compiled MEMORY block.
 *   USE_REAL_LLM     force real / stub mode explicitly ("1" enables it)
 *
 * Requires Node >= 18 (global fetch). Exits 0 when every check passes.
 */

import { execSync } from "node:child_process";
import { createRequire } from "node:module";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const require = createRequire(import.meta.url);

const DAEMON_URL = (process.env.HCRAB_BASE_URL ?? "http://127.0.0.1:8001").replace(/\/+$/, "");
const USE_REAL_LLM =
  /^(1|true|yes|on)$/i.test(process.env.USE_REAL_LLM ?? "") ||
  Boolean(
    process.env.LLM_API_KEY ||
      process.env.OPENAI_API_KEY ||
      process.env.ANTHROPIC_API_KEY ||
      process.env.OPENROUTER_API_KEY,
  );

let pass = 0;
let fail = 0;
function check(name, cond, extra) {
  if (cond) {
    pass++;
    console.log(`  PASS  ${name}`);
  } else {
    fail++;
    console.log(`  FAIL  ${name}${extra !== undefined ? `  ->  ${JSON.stringify(extra)}` : ""}`);
  }
}

let OUT;
const apiDir = () => path.join(OUT, "app", "api", "chat");
const extDir = () => path.join(OUT, "extension");

function compile() {
  OUT = fs.mkdtempSync(path.join(os.tmpdir(), "hcrab-ext-verify-"));
  const cmd = [
    "npx -y -p typescript@5.6.3 tsc",
    `--outDir "${OUT}" --rootDir .`,
    "--module commonjs --target es2022 --moduleResolution node --lib es2022,dom",
    "--strict --skipLibCheck",
    "app/api/chat/hcrab_client.ts app/api/chat/route.ts app/api/chat/llm.ts",
    "extension/hcrabChatClient.ts extension/chatController.ts",
  ].join(" ");
  execSync(cmd, { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
}

function loadRoute(daemonUrl) {
  process.env.HCRAB_BASE_URL = daemonUrl; // read by route.ts at module load
  for (const f of ["route.js", "hcrab_client.js"]) {
    delete require.cache[require.resolve(path.join(apiDir(), f))];
  }
  return require(path.join(apiDir(), "route.js"));
}

function serve(routeModule) {
  const server = http.createServer((req, res) => {
    if (req.method !== "POST" || !req.url.endsWith("/api/chat")) {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "not_found", message: "only POST /api/chat is served" }));
      return;
    }
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", async () => {
      const request = new Request(`http://${req.headers.host}${req.url}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: Buffer.concat(chunks).toString("utf8"),
      });
      try {
        const response = await routeModule.POST(request);
        const text = await response.text();
        res.writeHead(response.status, {
          "Content-Type": response.headers.get("content-type") ?? "application/json",
        });
        res.end(text);
      } catch (err) {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "harness_error", message: String(err) }));
      }
    });
  });
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () =>
      resolve({ server, origin: `http://127.0.0.1:${server.address().port}` }),
    );
  });
}

function deadPort() {
  const s = http.createServer();
  return new Promise((resolve) => {
    s.listen(0, "127.0.0.1", () => {
      const p = s.address().port;
      s.close(() => resolve(p));
    });
  });
}

// ---- grounded-stub helpers (mirror scripts/verify_chat_flow.mjs) ----------- //
const zoneA = (text) => {
  const m = String(text).match(/\[ZONE A[^\n]*\n([\s\S]*?)(?=\n\[ZONE |$)/);
  return m ? m[1] : "";
};
const activeLines = (a) => a.split("\n").filter((l) => l.includes("state=ACTIVE"));
const activeObject = (line) => {
  const parts = line.split("(state=")[0].split("|");
  return parts[parts.length - 1].trim();
};
function stubReply(messages) {
  const memory = messages.map((m) => m.content).join("\n");
  const line = activeLines(zoneA(memory)).pop();
  return line ? `[stub-llm] The active value is ${activeObject(line)}.` : "[stub-llm] I do not know.";
}

let apiServer;
let deadDaemonServer;

async function main() {
  console.log(`\nH-CRAB extension flow verification`);
  console.log(`  daemon : ${DAEMON_URL}`);
  console.log(`  LLM    : ${USE_REAL_LLM ? "real provider (key detected)" : "deterministic stub (no API key)"}\n`);

  console.log("[preflight] H-CRAB daemon");
  try {
    const res = await fetch(`${DAEMON_URL}/health`, { signal: AbortSignal.timeout(5000) });
    const health = await res.json();
    check(`daemon reachable (${health.status}, ${health.backend})`, res.ok && health.status === "ok", health);
  } catch (err) {
    console.log(`  FAIL  daemon unreachable at ${DAEMON_URL}: ${err}`);
    console.log(`\nStart it first, e.g.:\n  python -m neural_hcrab.api_server --host 127.0.0.1 --port 8001\n`);
    process.exitCode = 1;
    return;
  }

  console.log("\n[build] tsc -> temp CJS");
  compile();
  console.log(`  emitted to ${OUT}`);

  const llm = require(path.join(apiDir(), "llm.js"));
  const { HCrabChatClient, HCrabChatError, createMemorySessionStore } = require(
    path.join(extDir(), "hcrabChatClient.js"),
  );
  const { createChatController } = require(path.join(extDir(), "chatController.js"));

  const realGenerate = llm.generateReply;
  const llmCalls = [];
  llm.generateReply = async (messages, options) => {
    llmCalls.push(messages);
    return USE_REAL_LLM ? realGenerate(messages, options) : stubReply(messages);
  };

  const route = loadRoute(DAEMON_URL);
  const { server: apiSrv, origin } = await serve(route);
  apiServer = apiSrv;

  // The controller under test, wired exactly like the service worker does.
  const controller = createChatController(
    new HCrabChatClient({ apiBaseUrl: origin, storage: createMemorySessionStore(), sessionPrefix: "popup" }),
  );

  // ================== (a) Turn 1 -> Turn 2 memory recall ==================
  console.log("\n[a] Turn 1 -> Turn 2 memory recall");
  const t1 = await controller.sendTurn("The deployment region is Frankfurt.");
  check("turn 1 ok", t1.ok === true, t1);
  const sessionId = t1.ok ? t1.session_id : "";
  check("turn 1 returned a session_id", typeof sessionId === "string" && sessionId.length > 0, sessionId);
  check("session_id persisted (getSessionId matches)", (await controller.getSessionId()) === sessionId, sessionId);

  await controller.sendTurn("The deployment region is Virginia.");
  llmCalls.length = 0;
  const t2 = await controller.sendTurn("What is the deployment region?");

  check("turn 2 reuses the same session_id", t2.ok && t2.session_id === sessionId, t2.session_id);
  if (t2.ok) {
    const memory = llmCalls[0]?.map((m) => m.content).join("\n") ?? "";
    const zone = zoneA(memory);
    check("compiled memory: new value ACTIVE", activeLines(zone).some((l) => l.includes("Virginia")), zone.trim());
    check("compiled memory: old value not ACTIVE", !activeLines(zone).some((l) => l.includes("Frankfurt")), zone.trim());
    check("reply reflects the new value", t2.reply.includes("Virginia"), t2.reply);
    check("token_ledger == 0", t2.token_ledger === 0, t2.token_ledger);
  } else {
    check("turn 2 ok", false, t2);
  }

  // ========================= (b) session reset ============================
  console.log("\n[b] session reset starts a fresh conversation");
  const newId = await controller.resetSession();
  check("resetSession returns a new id", typeof newId === "string" && newId.length > 0, newId);
  check("new id differs from the old one", newId !== sessionId, { old: sessionId, next: newId });
  check("getSessionId reflects the reset id", (await controller.getSessionId()) === newId, newId);
  const t3 = await controller.sendTurn("Hello from the new session.");
  check("next turn uses the reset session_id", t3.ok && t3.session_id === newId, t3.session_id);

  // ============ (c) errors surface via userMessage (no crash) =============
  console.log("\n[c] failures surface via HCrabChatError.userMessage");

  // c1. provider failure (simulated outage)
  llm.generateReply = async () => {
    throw new llm.LlmError("simulated provider outage", {
      code: "llm_error",
      status: 502,
      details: { provider: "openrouter", upstreamStatus: 500 },
    });
  };
  const providerErr = await controller.sendTurn("trigger provider failure");
  check("provider failure -> ok:false, code llm_error", !providerErr.ok && providerErr.code === "llm_error", providerErr);
  check("provider failure -> status 502, retryable", !providerErr.ok && providerErr.status === 502 && providerErr.retryable === true, providerErr);
  check("provider failure -> userMessage displayable", !providerErr.ok && typeof providerErr.userMessage === "string" && providerErr.userMessage.length > 0, providerErr.userMessage);
  if (!providerErr.ok) console.log(`      userMessage: "${providerErr.userMessage}"`);

  // c2. backend unreachable (dead port)
  const dead = await deadPort();
  const offline = createChatController(
    new HCrabChatClient({ apiBaseUrl: `http://127.0.0.1:${dead}`, storage: createMemorySessionStore() }),
  );
  const netErr = await offline.sendTurn("backend down");
  check("backend down -> ok:false, code network_error", !netErr.ok && netErr.code === "network_error", netErr);
  check("backend down -> retryable", !netErr.ok && netErr.retryable === true, netErr);
  if (!netErr.ok) console.log(`      userMessage: "${netErr.userMessage}"`);

  // c3. memory daemon loss (same route handler, pointed at a dead daemon port)
  llm.generateReply = async (messages) => stubReply(messages);
  const deadRoute = loadRoute(`http://127.0.0.1:${dead}`);
  const { server: deadSrv, origin: deadOrigin } = await serve(deadRoute);
  deadDaemonServer = deadSrv;
  const lossy = createChatController(
    new HCrabChatClient({ apiBaseUrl: deadOrigin, storage: createMemorySessionStore() }),
  );
  const memErr = await lossy.sendTurn("daemon down");
  check("daemon down -> ok:false, code memory_unavailable", !memErr.ok && memErr.code === "memory_unavailable", memErr);
  check("daemon down -> userMessage displayable", !memErr.ok && typeof memErr.userMessage === "string" && memErr.userMessage.length > 0, memErr.userMessage);
  if (!memErr.ok) console.log(`      userMessage: "${memErr.userMessage}"`);

  console.log(`\n===== RESULT: ${pass} passed, ${fail} failed =====`);
  process.exitCode = fail === 0 ? 0 : 1;
}

main()
  .catch((err) => {
    console.error("\nHARNESS CRASH:", err);
    process.exitCode = 2;
  })
  .finally(() => {
    for (const s of [apiServer, deadDaemonServer]) if (s) s.close();
    if (OUT) fs.rmSync(OUT, { recursive: true, force: true });
  });
