# Memory benchmark harness

Runs memory systems on **LoCoMo** and **LongMemEval** with one shared token budget,
reader and judge. Systems: `hcrab`, plus baselines `bm25` and `recency`
(add Mem0 / Zep in `adapters/__init__.py`).

```bash
# offline smoke run (no API key): 1 conversation, 40 questions, all systems
python -m benchmarks.run_benchmark --dataset locomo --max-convs 1 --limit 40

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

Read the report's **WARNING** lines first. Numbers from the stub reader, the
deterministic judge, the hash-ngram encoder or `longmemeval_oracle` are not results.
`gold-in-context` is a reader-independent retrieval proxy (is the gold answer text in
the compiled context?); it under-counts systems that store facts in a different
surface form. Prefer the LLM reader/judge and the paired-difference table.
