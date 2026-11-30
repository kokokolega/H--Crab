#!/usr/bin/env node
/**
 * verify_chat_flow.mjs — end-to-end verification of the H-CRAB chat pipeline.
 *
 *     Python H-CRAB daemon  <-  POST /api/chat  <-  HCrabChatClient
 *     (127.0.0.1:8001)          (app/api/chat/route.ts)   (extension helper)
 *
 * What it does
 * ------------
 * 1. Compiles the TypeScript sources with `tsc` and loads them as CommonJS.
 * 2. Serves the *real* route handler over a local HTTP server (a stand-in for
 *    `next dev`, so the flow runs over real HTTP through the real client).
 * 3. Drives the three checks:
 *      Turn 1  store an initial fact          -> 200 + session_id
 *      Turn 2  store a conflicting fact, ask  -> ACTIVE state is the new one
 *      Fail    simulated provider + daemon loss -> clean HCrabChatError.userMessage
 *
 * Usage
 * -----
 *     node scripts/verify_chat_flow.mjs
 *
 * Environment
 * -----------
 *   HCRAB_BASE_URL      H-CRAB daemon base (default http://127.0.0.1:8001)
 *   LLM_API_KEY | OPENAI_API_KEY | ANTHROPIC_API_KEY | OPENROUTER_API_KEY
 *                       when set (or when USE_REAL_LLM is truthy), the *real*
 *                       provider call is exercised; when absent a deterministic
 *                       memory-grounded stub LLM is used (scenario 2 then
 *                       asserts on the compiled MEMORY block).
 *   USE_REAL_LLM        force real / stub mode explicitly ("1" enables it)
 *   SKIP_AUTH_CHECK     skip the pre-turn provider auth probe ("1" disables it)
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
  isTruthy(process.env.USE_REAL_LLM) ||
  Boolean(
    process.env.LLM_API_KEY ||
      process.env.OPENAI_API_KEY ||
      process.env.ANTHROPIC_API_KEY ||
      process.env.OPENROUTER_API_KEY,
  );

/** Treat "1"/"true"/"yes"/"on" (case-insensitive) as enabled. */
function isTruthy(value) {
  return /^(1|true|yes|on)$/i.test(value ?? "");
}

/** With a real key we probe provider auth before the multi-turn memory checks. */
const SKIP_AUTH_CHECK = isTruthy(process.env.SKIP_AUTH_CHECK);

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

// --------------------------------------------------------------------------- //
// 1. Compile the TypeScript sources
// --------------------------------------------------------------------------- //
function compile() {
  const out = fs.mkdtempSync(path.join(os.tmpdir(), "hcrab-verify-"));
  const cmd = [
    "npx -y -p typescript@5.6.3 tsc",
    `--outDir "${out}" --rootDir .`,
    "--module commonjs --target es2022 --moduleResolution node --lib es2022,dom",
    "--strict --skipLibCheck",
    "app/api/chat/hcrab_client.ts app/api/chat/route.ts app/api/chat/llm.ts extension/hcrabChatClient.ts",
  ].join(" ");
  execSync(cmd, { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] });
  return out;
}

/** Compiled layouts: source tree is preserved under the temp outDir. */
const apiDir = () => path.join(OUT, "app", "api", "chat");
const extDir = () => path.join(OUT, "extension");

// --------------------------------------------------------------------------- //
// 2. Serve the real route handler over HTTP (stand-in for `next dev`)
// --------------------------------------------------------------------------- //
function loadRoute(daemonUrl) {
  process.env.HCRAB_BASE_URL = daemonUrl; // read by route.ts at module load
  for (const f of ["route.js", "hcrab_client.js"]) {
    delete require.cache[require.resolve(path.join(apiDir(), f))];
  }
  return require(path.join(apiDir(), "route.js")); // llm.js stays cached -> stub survives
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

/** Reserve then release a port so connecting to it fails fast ("daemon down"). */
function deadPort() {
  const s = http.createServer();
  return new Promise((resolve) => {
    s.listen(0, "127.0.0.1", () => {
      const p = s.address().port;
      s.close(() => resolve(p));
    });
  });
}

// --------------------------------------------------------------------------- //
// 3. Helpers: memory parsing + deterministic grounded stub LLM
// --------------------------------------------------------------------------- //
/** Extract the ZONE A (identity & current state) section from a MEMORY render. */
function zoneA(text) {
  const m = String(text).match(/\[ZONE A[^\n]*\n([\s\S]*?)(?=\n\[ZONE |$)/);
  return m ? m[1] : "";
}

const activeLines = (a) => a.split("\n").filter((l) => l.includes("state=ACTIVE"));

/** Object value of a compiled line: `- S | P | OBJECT  (state=ACTIVE, conf=..)`. */
function activeObject(line) {
  const body = line.split("(state=")[0];
  const parts = body.split("|");
  return parts[parts.length - 1].trim();
}

/** Reads the ACTIVE value straight out of the compiled memory — a grounded reader. */
function stubReply(messages) {
  const memory = messages.map((m) => m.content).join("\n");
  const line = activeLines(zoneA(memory)).pop();
  return line ? `[stub-llm] The active value is ${activeObject(line)}.` : "[stub-llm] I do not know.";
}

// --------------------------------------------------------------------------- //
// 4. Provider / auth failure diagnostics
// --------------------------------------------------------------------------- //
/** Show only the shape of a secret, never the whole value. */
function maskKey(key) {
  if (!key) return "(none)";
  return key.length <= 12 ? `${key.slice(0, 3)}…(${key.length} chars)` : `${key.slice(0, 6)}…${key.slice(-4)}`;
}

const short = (s, n = 80) => (typeof s === "string" && s.length > n ? `${s.slice(0, n)}…` : s);

/** A failure we should explain rather than dump a stack trace for. */
function isProviderFailure(err) {
  return err instanceof HCrabChatError && (err.code === "llm_error" || err.code === "llm_not_configured");
}

const authReminder = () =>
  "For OpenRouter set OPENROUTER_API_KEY (or LLM_API_KEY) to a valid sk-or-v1- key, " +
  "remove stray quotes/whitespace, and confirm the key is active (not revoked).";

/** Print code/status/message plus the actionable auth hint from `details`. */
function printProviderHint(err, label = "request") {
  const d = err?.details && typeof err.details === "object" ? err.details : undefined;
  const hint = d?.authHint ?? d?.hint;
  console.log(`  [!] Provider failure (${label}): ${err?.name ?? "Error"}` + (err?.code ? ` code=${err.code}` : "") + (err?.status ? ` status=${err.status}` : ""));
  if (err?.message) console.log(`      message: ${short(err.message, 400)}`);
  if (hint) console.log(`      HINT: ${hint}`);
  else if (d?.upstreamDetail) console.log(`      upstream: ${short(String(d.upstreamDetail), 200)}`);
}

/** Sentinel used to unwind out of the turn sequence on a provider failure. */
class ProviderFailureStop extends Error {}

async function sendOrExplain(client, params, label) {
  try {
    return await client.sendChatMessage(params);
  } catch (err) {
    if (isProviderFailure(err)) {
      printProviderHint(err, label);
      if (USE_REAL_LLM) console.log(`      FIX: ${authReminder()}`);
      throw new ProviderFailureStop(label);
    }
    throw err;
  }
}

// --------------------------------------------------------------------------- //
// Main
// --------------------------------------------------------------------------- //
let OUT;
let apiServer;
let deadDaemonServer;
let origin;
let deadOrigin;
let HCrabChatClient;
let HCrabChatError;
let createMemorySessionStore;

async function main() {
  console.log(`\nH-CRAB chat flow verification`);
  console.log(`  daemon   : ${DAEMON_URL}`);
  console.log(`  LLM      : ${USE_REAL_LLM ? "real provider (key detected)" : "deterministic stub (no API key)"}\n`);

  // ---- preflight: daemon up? ----------------------------------------------
  console.log("[preflight] H-CRAB daemon");
  let health;
  try {
    const res = await fetch(`${DAEMON_URL}/health`, { signal: AbortSignal.timeout(5000) });
    health = await res.json();
    check(`daemon reachable (${health.status}, ${health.backend})`, res.ok && health.status === "ok", health);
  } catch (err) {
    console.log(`  FAIL  daemon unreachable at ${DAEMON_URL}: ${err}`);
    console.log(`\nStart it first, e.g.:\n  python -m neural_hcrab.api_server --host 127.0.0.1 --port 8001\n`);
    process.exitCode = 1;
    return;
  }

  // ---- compile + wire up ---------------------------------------------------
  console.log("\n[build] tsc -> temp CJS");
  OUT = compile();
  console.log(`  emitted to ${OUT}`);

  const llm = require(path.join(apiDir(), "llm.js"));
  ({ HCrabChatClient, HCrabChatError, createMemorySessionStore } = require(
    path.join(extDir(), "hcrabChatClient.js"),
  ));

  // Record every LLM call so we can assert on the grounded payload; delegate to
  // the real provider when a key is present, otherwise to the deterministic stub.
  const realGenerate = llm.generateReply;
  const llmCalls = [];
  llm.generateReply = async (messages, options) => {
    llmCalls.push(messages);
    return USE_REAL_LLM ? realGenerate(messages, options) : stubReply(messages);
  };

  const route = loadRoute(DAEMON_URL);
  ({ server: apiServer, origin } = await serve(route));

  const client = new HCrabChatClient({
    apiBaseUrl: origin,
    storage: createMemorySessionStore(),
  });
  const sessionId = `verify-${Date.now().toString(36)}`;

  // ---- preflight: LLM auth (real provider only) ---------------------------
  // Probe the provider before the multi-turn memory checks so a bad/revoked key
  // is reported immediately with a clear hint instead of a stack trace mid-run.
  if (USE_REAL_LLM && !SKIP_AUTH_CHECK) {
    console.log("\n[preflight] LLM auth check");
    const cfg = llm.resolveConfig();
    console.log(`  provider : ${cfg.provider}`);
    console.log(`  baseUrl  : ${cfg.baseUrl}`);
    console.log(`  model    : ${cfg.model}`);
    console.log(`  key      : ${maskKey(cfg.apiKey)}`);
    try {
      const probe = await realGenerate([
        { role: "system", content: "You are a health probe. Reply with the single word: pong." },
        { role: "user", content: "ping" },
      ]);
      check(`provider accepted the key (reply: ${JSON.stringify(short(probe, 40))})`, probe.trim() !== "");
    } catch (err) {
      printProviderHint(err, "auth check");
      check("provider accepted the key", false, short(err?.message ?? String(err), 200));
      console.log("\n  The multi-turn memory checks need a working key.");
      console.log(`  FIX: ${authReminder()}`);
      console.log(`\n===== RESULT: ${pass} passed, ${fail} failed (stopped: LLM auth check failed) =====`);
      process.exitCode = 1;
      return;
    }
  }

  // ======================= 1) Turn 1: store a fact =========================
  // Provider failures are explained (not dumped) and end the run cleanly.
  try {
    console.log("\n[1] Turn 1 — store the initial fact");
    const first = await sendOrExplain(
      client,
      { message: "The deployment region is Frankfurt.", sessionId },
      "turn 1",
    );
    console.log(`  reply: ${JSON.stringify(first.reply)}`);
    console.log(`  session_id=${first.session_id} context_tokens=${first.context_tokens}`);
    check("HTTP 200 (client resolved without throwing)", true);
    check("session_id echoed back", first.session_id === sessionId, first.session_id);
    check("reply non-empty", typeof first.reply === "string" && first.reply.trim() !== "", first.reply);
    check("token_ledger == 0", first.token_ledger === 0, first.token_ledger);
    check("max_context_tokens == 1500", first.max_context_tokens === 1500, first.max_context_tokens);

    // ===================== 2) Turn 2: conflicting fact =====================
    console.log("\n[2] Turn 2 — supersede the fact, then ask");
    await sendOrExplain(client, { message: "The deployment region is Virginia.", sessionId }, "turn 2 (store)");
    llmCalls.length = 0; // keep only the ask-turn payload
    const asked = await sendOrExplain(
      client,
      { message: "What is the deployment region?", sessionId },
      "turn 2 (ask)",
    );

    const compiledMemory = llmCalls[0]?.map((m) => m.content).join("\n") ?? "";
    const zone = zoneA(compiledMemory);
    console.log("  --- compiled ZONE A (what the LLM sees) ---");
    console.log(zone.trim().split("\n").map((l) => `  ${l}`).join("\n"));
    console.log(`  reply: ${JSON.stringify(asked.reply)}`);

    check("new value is ACTIVE in compiled memory", activeLines(zone).some((l) => l.includes("Virginia")), zone.trim());
    check("old value is no longer ACTIVE", !activeLines(zone).some((l) => l.includes("Frankfurt")), zone.trim());
    check("reply reflects the new value", asked.reply.includes("Virginia"), asked.reply);
    if (!USE_REAL_LLM) {
      check("reply does not repeat the superseded value", !asked.reply.includes("Frankfurt"), asked.reply);
    }
  } catch (err) {
    if (err instanceof ProviderFailureStop) {
      console.log(`\n===== RESULT: ${pass} passed, ${fail} failed (stopped: LLM provider failure) =====`);
      process.exitCode = 1;
      return;
    }
    throw err;
  }

  // ======================= 3) Failure handling ============================
  console.log("\n[3] Failure handling — errors must surface via HCrabChatError.userMessage");

  // 3a. provider failure (simulated outage)
  llm.generateReply = async () => {
    throw new llm.LlmError("simulated provider outage", {
      code: "llm_error",
      status: 502,
      details: { provider: "openai", upstreamStatus: 500 },
    });
  };
  await expectClientError(client, { code: "llm_error", status: 502 }, "provider failure -> llm_error");

  // 3b. provider not configured
  llm.generateReply = async () => {
    throw new llm.LlmNotConfiguredError();
  };
  await expectClientError(client, { code: "llm_not_configured", status: 501 }, "no API key -> llm_not_configured");

  // 3c. daemon loss: same route handler, pointed at a dead daemon port
  llm.generateReply = async (messages) => stubReply(messages);
  const dead = await deadPort();
  const deadRoute = loadRoute(`http://127.0.0.1:${dead}`);
  ({ server: deadDaemonServer, origin: deadOrigin } = await serve(deadRoute));
  const lossyClient = new HCrabChatClient({
    apiBaseUrl: deadOrigin,
    storage: createMemorySessionStore(),
  });
  await expectClientError(lossyClient, { code: "memory_unavailable", status: 503 }, "daemon down -> memory_unavailable");

  console.log(`\n===== RESULT: ${pass} passed, ${fail} failed =====`);
  process.exitCode = fail === 0 ? 0 : 1;
}

async function expectClientError(client, expected, label) {
  try {
    await client.sendChatMessage({ message: "hello there" });
    check(label, false, "expected an HCrabChatError, request succeeded");
  } catch (err) {
    const typ = err instanceof HCrabChatError;
    check(
      `${label} [code=${expected.code}, status=${expected.status}]`,
      typ && err.code === expected.code && err.status === expected.status,
      { name: err?.name, code: err?.code, status: err?.status },
    );
    check(
      `${label} -> userMessage is displayable`,
      typeof err?.userMessage === "string" && err.userMessage.length > 0,
      err?.userMessage,
    );
    if (typ) console.log(`        userMessage: "${err.userMessage}"`);
  }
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
