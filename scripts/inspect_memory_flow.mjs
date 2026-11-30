#!/usr/bin/env node
/**
 * inspect_memory_flow.mjs — deep inspection of the H-CRAB memory + backend flow.
 *
 *     Python H-CRAB daemon  <-  POST /api/chat  <-  HCrabChatClient
 *     (127.0.0.1:8001)          (app/api/chat/route.ts)
 *
 * Unlike verify_chat_flow.mjs (pass/fail), this prints the *reasoning*:
 *
 *   [A] Supersession & recall trace — per turn: the ZONE A block the model saw,
 *       the reply and the token accounting.
 *   [B] Engine verdicts — the raw SUPERSEDE / CONTRADICT / ENTAIL decisions and
 *       resulting ACTIVE / DISPUTED / SUPERSEDED states (straight from /ingest).
 *   [C] Context-budget growth over many turns (context_tokens vs 1500) and a
 *       stale/noisy-context scan of the compiled zones.
 *   [D] Resilience — daemon loss, empty/error LLM, ingest failure, bad input —
 *       asserting session state is not corrupted and no stack traces leak.
 *
 * Environment: HCRAB_BASE_URL (default http://127.0.0.1:8001).
 * Requires Node >= 18. Exits 0 when every assertion passes.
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
const RUN = Date.now().toString(36);

let pass = 0;
let fail = 0;
const check = (name, cond, extra) => {
  if (cond) { pass++; console.log(`  PASS  ${name}`); }
  else { fail++; console.log(`  FAIL  ${name}${extra !== undefined ? `  ->  ${JSON.stringify(extra)}` : ""}`); }
};
const note = (msg) => console.log(`  · ${msg}`);

// --------------------------------------------------------------------------- //
// Harness (compile + serve the real route handler)
// --------------------------------------------------------------------------- //
let OUT;
const apiDir = () => path.join(OUT, "app", "api", "chat");
const extDir = () => path.join(OUT, "extension");

function compile() {
  OUT = fs.mkdtempSync(path.join(os.tmpdir(), "hcrab-inspect-"));
  execSync(
    [
      "npx -y -p typescript@5.6.3 tsc",
      `--outDir "${OUT}" --rootDir .`,
      "--module commonjs --target es2022 --moduleResolution node --lib es2022,dom",
      "--strict --skipLibCheck",
      "app/api/chat/hcrab_client.ts app/api/chat/route.ts app/api/chat/llm.ts",
      "extension/hcrabChatClient.ts",
    ].join(" "),
    { cwd: ROOT, stdio: ["ignore", "ignore", "inherit"] },
  );
}

function loadRoute(daemonUrl) {
  process.env.HCRAB_BASE_URL = daemonUrl;
  for (const f of ["route.js", "hcrab_client.js"]) {
    delete require.cache[require.resolve(path.join(apiDir(), f))];
  }
  return require(path.join(apiDir(), "route.js"));
}

/** Serve any (req,res) handler over an ephemeral port. */
function serveHandler(handler) {
  const server = http.createServer(handler);
  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve({ server, origin: `http://127.0.0.1:${server.address().port}` }));
  });
}

function serveRoute(routeModule) {
  return serveHandler((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", async () => {
      const request = new Request(`http://${req.headers.host}${req.url}`, {
        method: req.method,
        headers: { "Content-Type": "application/json" },
        body: req.method === "GET" ? undefined : Buffer.concat(chunks).toString("utf8"),
      });
      try {
        const response = await routeModule.POST(request);
        const text = await response.text();
        res.writeHead(response.status, { "Content-Type": response.headers.get("content-type") ?? "application/json" });
        res.end(text);
      } catch (err) {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: "harness_error", message: String(err) }));
      }
    });
  });
}

/** Proxy the real daemon, optionally breaking one endpoint (ingest). */
function serveProxy(daemonUrl, { failIngest = false } = {}) {
  return serveHandler((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", async () => {
      if (failIngest && req.url.endsWith("/ingest")) {
        res.writeHead(500, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ detail: "simulated ingest failure" }));
        return;
      }
      try {
        const upstream = await fetch(daemonUrl + req.url, {
          method: req.method,
          headers: { "Content-Type": "application/json" },
          body: req.method === "GET" ? undefined : Buffer.concat(chunks),
        });
        const text = await upstream.text();
        res.writeHead(upstream.status, { "Content-Type": "application/json" });
        res.end(text);
      } catch (err) {
        res.writeHead(502, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ detail: String(err) }));
      }
    });
  });
}

function deadPort() {
  const s = http.createServer();
  return new Promise((resolve) => {
    s.listen(0, "127.0.0.1", () => {
      const port = s.address().port;
      s.close(() => resolve(port));
    });
  });
}

// --------------------------------------------------------------------------- //
// Memory parsing helpers
// --------------------------------------------------------------------------- //
const zoneBlock = (text, letter) => {
  const re = new RegExp(`\\[ZONE ${letter}[^\\n]*\\n([\\s\\S]*?)(?=\\n\\[ZONE |$)`);
  const m = String(text).match(re);
  return m ? m[1].trim() : "";
};
const zoneA = (text) => zoneBlock(text, "A");
const stateLines = (block, state) => block.split("\n").filter((l) => l.includes(`state=${state}`));
const asObj = (line) => {
  const parts = line.split("(state=")[0].split("|");
  return parts[parts.length - 1].trim();
};

/** Deterministic grounded stub: summarises the ACTIVE state it is shown. */
function stubReply(messages) {
  const memory = messages.map((m) => m.content).join("\n");
  const act = stateLines(zoneA(memory), "ACTIVE");
  if (!act.length) return "[stub] I do not know.";
  return `[stub] ACTIVE: ${act.map(asObj).join(", ")}`;
}

const STACK_RE = /(\n\s+at\s+\S+:\d+)|(\bFile "[^"]+", line \d+)|(Traceback \(most recent call last\))/;
const assertNoStack = (label, obj) => {
  const s = JSON.stringify(obj);
  check(`${label}: no stack trace leaked`, !STACK_RE.test(s), s.slice(0, 200));
};

async function postChat(origin, body, sessionId) {
  const res = await fetch(`${origin}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, ...body }),
  });
  const text = await res.text();
  let json;
  try { json = JSON.parse(text); } catch { json = { raw: text }; }
  return { status: res.status, body: json };
}

// --------------------------------------------------------------------------- //
// Phases
// --------------------------------------------------------------------------- //
let llm, HCrabChatClient, llmCalls, llmMode;

async function phaseA(origin) {
  console.log("\n[A] Supersession & recall trace (ZONE A the model saw, per turn)");
  const sid = `probeA-${RUN}`;
  const turns = [
    "The deployment region is Frankfurt.",
    "The deployment region is Virginia.",
    "What is the deployment region?",
    "Our infrastructure budget is 5 million dollars.",
    "Our infrastructure budget is 8 million dollars.",
    "What is our infrastructure budget?",
    "Alice reports the primary server is in Berlin.",
    "Bob reports the primary server is in Paris.",
    "Where is the primary server?",
  ];
  for (const [i, msg] of turns.entries()) {
    llmCalls.length = 0;
    const { status, body } = await postChat(origin, { message: msg }, sid);
    const seen = llmCalls[0]?.map((m) => m.content).join("\n") ?? "";
    const za = zoneA(seen).split("\n").filter(Boolean);
    console.log(`\n  Turn ${i + 1}: "${msg}"`);
    console.log(`    HTTP ${status}  context_tokens=${body.context_tokens}/${body.max_context_tokens}  token_ledger=${body.token_ledger}`);
    console.log(`    reply: ${JSON.stringify(body.reply ?? body.message)}`);
    console.log(`    ZONE A seen by the model:`);
    if (!za.length) console.log("      - (empty)");
    for (const line of za) console.log(`      ${line}`);
    check(`turn ${i + 1} ok`, status === 200 && typeof body.reply === "string", { status, body });
  }
  return sid;
}

async function phaseB() {
  console.log("\n[B] Engine verdicts — raw SUPERSEDE / CONTRADICT / ENTAIL decisions");
  const sid = `probeB-${RUN}`;
  const turns = [
    "The deployment region is Frankfurt.",
    "The deployment region is Virginia.",
    "The deployment region is Virginia.",
    "Please correct: the deployment region is Frankfurt.",
    "Alice reports the primary server is in Berlin.",
    "Bob reports the primary server is in Paris.",
    "Actually the primary server is in Berlin.",
  ];
  for (const [i, msg] of turns.entries()) {
    const res = await fetch(`${DAEMON_URL}/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sid, user_message: msg }),
    });
    const j = await res.json();
    const acts = (j.user?.acts ?? []).map((a) => a.act).join(",") || "?";
    const conflicts = (j.user?.conflicts ?? []).map((c) => `${c.verdict}(${c.detail})`).join("; ") || "(none)";
    const props = (j.user?.propositions ?? []).map((p) => `${p.predicate_surface ?? "?"}=${p.object_literal ?? p.object_id ?? "?"}[${p.nli_state}]`).join(", ") || "(none)";
    console.log(`\n  Turn ${i + 1}: "${msg}"`);
    console.log(`    act=${acts}`);
    console.log(`    verdicts: ${conflicts}`);
    console.log(`    resulting props: ${props}`);
  }
  const ctx = await fetch(`${DAEMON_URL}/context`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sid, user_message: "primary server deployment region" }),
  });
  const cj = await ctx.json();
  console.log("\n  Final compiled ZONE A:");
  for (const line of zoneA(cj.memory).split("\n").filter(Boolean)) console.log(`    ${line}`);
  note("superseded/retracted rows are excluded from props_as_of(), so they never enter MEMORY");
  return sid;
}

async function phaseC(origin) {
  console.log("\n[C] Context-budget growth over many turns");
  const sid = `probeC-${RUN}`;
  const facts = [
    "The deployment region is Frankfurt.", "Our infrastructure budget is 8 million dollars.",
    "The release channel is stable.", "Alice owns the billing service.", "Bob owns the search service.",
    "The primary datastore is PostgreSQL.", "The cache layer is Redis.", "We deploy weekly on Tuesdays.",
    "The on-call rotation is weekly.", "The API gateway is Kong.", "Dashboards live in Grafana.",
    "Logs are shipped to Loki.", "The mobile client is React Native.", "The web client is Next.js.",
    "The auth provider is Auth0.", "Feature flags use LaunchDarkly.", "The CI runner is GitHub Actions.",
    "The object store is S3.", "The queue is Kafka.", "The search index is OpenSearch.",
    "The ML runtime is ONNX.", "The primary language is Python.", "The secondary language is TypeScript.",
    "The design system is Tailwind.", "The incident channel is #incidents.", "The SLO is 99.9 percent.",
    "Backups run nightly.", "The staging region is Ohio.", "The DR region is Oregon.", "The CDN is Cloudflare.",
  ];
  const tokens = [];
  for (const [i, msg] of facts.entries()) {
    const { status, body } = await postChat(origin, { message: msg }, sid);
    if (status !== 200) { check(`turn ${i + 1} ok`, false, body); continue; }
    tokens.push(body.context_tokens);
    if ((i + 1) % 10 === 0 || i < 3) {
      console.log(`    turn ${String(i + 1).padStart(2)}: context_tokens=${String(body.context_tokens).padStart(4)}/${body.max_context_tokens}`);
    }
  }
  llmCalls.length = 0;
  const { body: finalBody } = await postChat(origin, { message: "Summarise everything you know." }, sid);
  const seen = llmCalls[0]?.map((m) => m.content).join("\n") ?? "";
  const za = zoneA(seen);
  const zb = zoneBlock(seen, "B");
  const zc = zoneBlock(seen, "C");
  console.log(`\n  After ${facts.length} facts: context_tokens=${finalBody.context_tokens}/${finalBody.max_context_tokens}`);
  console.log(`  zone sizes: A=${za.split("\n").filter(Boolean).length} B=${zb.split("\n").filter(Boolean).length} C=${zc.split("\n").filter(Boolean).length}`);
  check("context never exceeds the 1500 budget", tokens.every((t) => t <= 1500) && finalBody.context_tokens <= 1500, Math.max(...tokens, finalBody.context_tokens));
  check("token_ledger stays 0 (zero external LLM calls)", finalBody.token_ledger === 0, finalBody.token_ledger);

  const staleInB = stateLines(zb, "SUPERSEDED").concat(stateLines(zb, "RETRACTED"));
  note(`stale (SUPERSEDED/RETRACTED) entries inside ZONE B: ${staleInB.length}`);
  if (staleInB.length) for (const l of staleInB.slice(0, 5)) console.log(`      STALE: ${l}`);
  // ZONE C is an episodic log: shows recent turns, incl. the assistant's own "[stub]" lines.
  const zcStub = zc.split("\n").filter((l) => l.includes("[stub]"));
  note(`ZONE C episodic lines echoing the assistant's own stub replies: ${zcStub.length}`);
  return sid;
}

async function phaseD(route, origin) {
  console.log("\n[D] Resilience — failures must not corrupt state or leak stacks");

  // D1. daemon unavailable
  const dead = await deadPort();
  const deadRoute = loadRoute(`http://127.0.0.1:${dead}`);
  const { server: deadSrv, origin: deadOrigin } = await serveRoute(deadRoute);
  const d1 = await postChat(deadOrigin, { message: "hello" }, `probeD1-${RUN}`);
  check("daemon down -> 503 memory_unavailable", d1.status === 503 && d1.body.error === "memory_unavailable", d1);
  assertNoStack("daemon down", d1.body);
  deadSrv.close();

  // D2. empty LLM reply (must be rejected BEFORE ingest)
  llmMode.value = "empty";
  const sid2 = `probeD2-${RUN}`;
  const d2 = await postChat(origin, { message: "The secret code name is Zephyr." }, sid2);
  check("empty LLM reply -> 502 llm_empty_reply", d2.status === 502 && d2.body.error === "llm_empty_reply", d2);
  assertNoStack("empty reply", d2.body);
  llmMode.value = "stub";
  const d2ctx = await fetch(`${DAEMON_URL}/context`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sid2, user_message: "secret code name Zephyr" }),
  }).then((r) => r.json());
  check("empty-reply turn did NOT mutate memory (no ingest)", !d2ctx.memory.includes("Zephyr"), zoneA(d2ctx.memory));

  // D3. provider error (must be rejected BEFORE ingest)
  llmMode.value = "throw";
  const sid3 = `probeD3-${RUN}`;
  const d3 = await postChat(origin, { message: "The recovery phrase is Blue Harbour." }, sid3);
  check("LLM error -> 502 llm_error", d3.status === 502 && d3.body.error === "llm_error", d3);
  assertNoStack("llm error", d3.body);
  llmMode.value = "stub";
  const d3ctx = await fetch(`${DAEMON_URL}/context`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sid3, user_message: "recovery phrase Blue Harbour" }),
  }).then((r) => r.json());
  check("llm-error turn did NOT mutate memory (no ingest)", !d3ctx.memory.includes("Blue Harbour"), zoneA(d3ctx.memory));

  // D4. ingest failure -> response still 200 (best-effort), memory unchanged
  const { server: proxySrv, origin: proxyOrigin } = await serveProxy(DAEMON_URL, { failIngest: true });
  const proxyRoute = loadRoute(proxyOrigin);
  const { server: proxyRouteSrv, origin: proxyRouteOrigin } = await serveRoute(proxyRoute);
  const sid4 = `probeD4-${RUN}`;
  const d4 = await postChat(proxyRouteOrigin, { message: "The backup contact is Dana." }, sid4);
  check("ingest failure -> still 200 with a reply", d4.status === 200 && typeof d4.body.reply === "string", d4);
  assertNoStack("ingest failure", d4.body);
  const d4ctx = await fetch(`${DAEMON_URL}/context`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sid4, user_message: "backup contact Dana" }),
  }).then((r) => r.json());
  check("failed ingest left memory unchanged (no partial turn)", !d4ctx.memory.includes("Dana"), zoneA(d4ctx.memory));
  proxySrv.close();
  proxyRouteSrv.close();

  // D5. bad input
  const d5a = await postChat(origin, { message: "hi" }, "");
  check("empty session_id -> 400 invalid_request", d5a.status === 400 && d5a.body.error === "invalid_request", d5a);
  assertNoStack("empty session_id", d5a.body);
  const d5b = await postChat(origin, { message: "" }, `probeD5-${RUN}`);
  check("empty message -> 400 invalid_request", d5b.status === 400 && d5b.body.error === "invalid_request", d5b);
  const d5c = await postChat(origin, { message: "hi" }, "../etc/passwd");
  check("path-traversal session_id is rejected (no leak)", d5c.status >= 400 && ["memory_error", "memory_validation_error"].includes(d5c.body.error), d5c);
  assertNoStack("bad session_id", d5c.body);
  const d5d = await fetch(`${origin}/api/chat`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{not json" });
  const d5dj = await d5d.json();
  check("malformed JSON -> 400 invalid_json", d5d.status === 400 && d5dj.error === "invalid_json", d5dj);
  assertNoStack("invalid json", d5dj);
}

// --------------------------------------------------------------------------- //
async function main() {
  console.log(`\nH-CRAB memory/flow inspection`);
  console.log(`  daemon : ${DAEMON_URL}\n`);

  const health = await fetch(`${DAEMON_URL}/health`).then((r) => r.json()).catch(() => null);
  if (!health || health.status !== "ok") {
    console.log(`  FAIL  daemon unreachable at ${DAEMON_URL}`);
    process.exitCode = 1;
    return;
  }
  note(`health: ${health.status} backend=${health.backend} sessions=${health.active_sessions}/${health.max_sessions} budget=${health.default_max_context_tokens}`);

  compile();
  llm = require(path.join(apiDir(), "llm.js"));
  ({ HCrabChatClient } = require(path.join(extDir(), "hcrabChatClient.js")));
  llmCalls = [];
  llmMode = { value: "stub" };
  llm.generateReply = async (messages) => {
    llmCalls.push(messages);
    if (llmMode.value === "throw") throw new llm.LlmError("simulated provider outage", { code: "llm_error", status: 502 });
    if (llmMode.value === "empty") return "";
    return stubReply(messages);
  };

  const route = loadRoute(DAEMON_URL);
  const { server, origin } = await serveRoute(route);

  try {
    await phaseA(origin);
    await phaseB();
    await phaseC(origin);
    await phaseD(route, origin);
  } finally {
    server.close();
  }

  console.log(`\n===== RESULT: ${pass} passed, ${fail} failed =====`);
  process.exitCode = fail === 0 ? 0 : 1;
}

main()
  .catch((err) => { console.error("\nHARNESS CRASH:", err); process.exitCode = 2; })
  .finally(() => { if (OUT) fs.rmSync(OUT, { recursive: true, force: true }); });