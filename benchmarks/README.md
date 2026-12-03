# Memory benchmark harness

Runs memory systems on **LoCoMo**, **LongMemEval** and a tiny **golden** slice
with one shared token budget, reader and judge. Systems: `hcrab`, plus baselines
`bm25`, `recency` and `longcontext` (add Mem0 / Zep in `adapters/__init__.py`).

`longcontext` is the "stuff the whole history into the prompt" baseline: by
default it ignores the shared token budget (cap it with `--long-context-cap`),
so its context size / reader bill grow with the corpus — the honest cost
alternative to a memory layer.

```bash
# offline smoke run (no API key): 1 conversation, 40 questions, all systems
python -m benchmarks.run_benchmark --dataset locomo --max-convs 1 --limit 40

# tiny offline golden slice: Hinglish/spanish, knowledge-update, temporal, abstention
python -m benchmarks.run_benchmark --dataset golden --systems hcrab,bm25,recency,longcontext \
    --reader extractive --judge deterministic --price-per-1m-tokens 0.15

# real run: set a key first (LLM_API_KEY | OPENAI_API_KEY | OPENROUTER_API_KEY,
# optional LLM_MODEL / LLM_BASE_URL), and put the ONNX model in place so H-CRAB
# does not fall back to the hash encoder.
python -m benchmarks.run_benchmark --dataset locomo --full --reader llm --judge llm
python -m benchmarks.run_benchmark --dataset longmemeval_s --limit 100 --reader llm --judge llm

# rebuild reports from saved records
python -m benchmarks.run_benchmark --out benchmarks/results/<run> --rescore
```

Outputs in `--out` (default `benchmarks/results/<dataset>-<ts>/`, git-ignored):
`records.jsonl`, `report.json`, `report.md`.

The report's **Cost (ingest)** table gives `tokens_per_1000_turns` (exact) and
`usd_per_1000_turns` (needs `--price-per-1m-tokens`, USD per 1M tokens). H-CRAB's
is `0` — it ingests a turn with no external LLM call.

Read the report's **WARNING** lines first. Numbers from the stub reader, the
deterministic judge, the hash-ngram encoder, the `golden` slice or
`longmemeval_oracle` are not results. `gold-in-context` is a reader-independent
retrieval proxy (is the gold answer text in the compiled context?); it
under-counts systems that store facts in a different surface form. Prefer the
LLM reader/judge and the paired-difference table.
