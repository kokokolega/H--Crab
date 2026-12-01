"""Benchmark CLI: run memory systems on LoCoMo / LongMemEval with one reader + judge.

Examples (from the repo root)::

    # offline smoke run, no API key, 3 systems on 40 LoCoMo questions
    python -m benchmarks.run_benchmark --dataset locomo --limit 40

    # real run: LLM reader + judge (set LLM_API_KEY / OPENROUTER_API_KEY first)
    python -m benchmarks.run_benchmark --dataset locomo --full --reader llm --judge llm

    # the harder LongMemEval split (downloads on first use)
    python -m benchmarks.run_benchmark --dataset longmemeval_s --limit 100 --reader llm --judge llm

Outputs (``--out``): ``records.jsonl`` (one line per system x question, written
incrementally), ``report.json`` and ``report.md``. ``--rescore`` rebuilds the
reports from an existing ``records.jsonl`` without re-running anything.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.adapters import REGISTRY, build_adapter  # noqa: E402
from benchmarks.adapters.base import percentile  # noqa: E402
from benchmarks.datasets import load_dataset  # noqa: E402
from benchmarks.judge import Judge  # noqa: E402
from benchmarks.metrics import answer_recall, build_report, render_markdown  # noqa: E402
from benchmarks.readers import ABSTAIN_TEXT, ExtractiveReader, LlmReader, build_reader  # noqa: E402


def _make_reader(mode: str):
    if mode == "extractive":
        return ExtractiveReader()
    if mode == "llm":
        if not LlmReader.available():
            raise SystemExit("--reader llm needs LLM_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY")
        return LlmReader()
    return build_reader(prefer_llm=True)


def _make_judge(mode: str) -> Judge:
    if mode == "deterministic":
        return Judge(prefer_llm=False)
    j = Judge(prefer_llm=True)
    if mode == "llm" and not j.uses_llm:
        raise SystemExit("--judge llm needs LLM_API_KEY / OPENAI_API_KEY / OPENROUTER_API_KEY")
    return j


def _restrict(convs, max_convs: int, limit: int, full: bool, seed: int):
    """Keep the first ``max_convs`` conversations; optionally sample ``limit`` questions
    (deterministic) inside them. Cheap smoke runs: ingest cost scales with conversations."""
    import random

    from benchmarks.datasets.schema import Conversation

    convs = convs[: max_convs]
    if full or not limit:
        return convs
    pairs = [(ci, qi) for ci, c in enumerate(convs) for qi in range(len(c.questions))]
    random.Random(seed).shuffle(pairs)
    keep: Dict[int, List[int]] = {}
    for ci, qi in pairs[: int(limit)]:
        keep.setdefault(ci, []).append(qi)
    out = []
    for ci in sorted(keep):
        c = convs[ci]
        out.append(Conversation(conversation_id=c.conversation_id, sessions=c.sessions,
                                questions=[c.questions[i] for i in sorted(keep[ci])],
                                speakers=c.speakers, dataset=c.dataset, meta=c.meta))
    return out


def _backend_of(adapter) -> str:
    sess = getattr(adapter, "_session", None)
    try:
        return str(sess.engine.backend_name)  # type: ignore[union-attr]
    except Exception:
        return "n/a"


def _score_report(records: List[Dict[str, Any]], meta: Dict[str, Any], out: Path) -> None:
    by_sys: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_sys.setdefault(r["system"], []).append(r)
    report = build_report(by_sys, meta)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    out = Path(args.out) if args.out else ROOT / "benchmarks" / "results" / f"{args.dataset}-{int(time.time())}"
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"

    if args.rescore:
        records = [json.loads(ln) for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        meta = json.loads((out / "report.json").read_text(encoding="utf-8"))["meta"] if (out / "report.json").exists() else {}
        _score_report(records, meta, out)
        print(f"rescored {len(records)} records -> {out}")
        return 0

    if args.max_convs:
        convs = load_dataset(args.dataset, full=True, seed=args.seed, allow_download=not args.no_download)
        convs = _restrict(convs, args.max_convs, args.limit, args.full, args.seed)
    else:
        convs = load_dataset(args.dataset, limit=args.limit, full=args.full, seed=args.seed,
                             allow_download=not args.no_download)
    n_q = sum(len(c.questions) for c in convs)
    reader = _make_reader(args.reader)
    judge = _make_judge(args.judge)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in systems:
        if s not in REGISTRY:
            raise SystemExit(f"unknown system {s!r}; choose from {sorted(REGISTRY)}")

    warnings: List[str] = []
    if isinstance(reader, ExtractiveReader):
        warnings.append("extractive STUB reader: scores are a lower bound on retrieval quality, not reader quality.")
    if not judge.uses_llm:
        warnings.append("deterministic judge (F1 >= 0.5): no semantic equivalence, paraphrases count as wrong.")
    if args.dataset == "longmemeval_oracle":
        warnings.append("longmemeval_oracle contains only evidence sessions (no haystack): it does not test retrieval. Use longmemeval_s.")

    meta: Dict[str, Any] = {
        "dataset": args.dataset, "n_questions": n_q, "n_conversations": len(convs), "seed": args.seed,
        "budget": args.budget, "reader": reader.name, "judge": judge.name, "systems": systems,
        "warnings": warnings, "ingest": {}, "errors": 0,
    }

    records: List[Dict[str, Any]] = []
    t_start = time.time()
    with rec_path.open("w", encoding="utf-8") as fh:
        for system in systems:
            adapter = build_adapter(system, max_context_tokens=args.budget,
                                    **({"transport": args.transport} if system == "hcrab" else {}))
            if not adapter.available():
                print(f"[skip] {system}: {adapter.unavailable_reason()}")
                continue
            ing = {"turns": 0, "failed_turns": 0, "external_llm_tokens": 0, "lat": []}
            done = 0
            for ci, conv in enumerate(convs, 1):
                adapter.reset(conv.conversation_id)
                if system == "hcrab":
                    meta["backend"] = _backend_of(adapter)
                stats = adapter.ingest(conv)
                ing["turns"] += stats.turns
                ing["failed_turns"] += stats.failed_turns
                ing["external_llm_tokens"] += stats.external_llm_tokens
                ing["lat"].extend(stats.latency_ms)
                for q in conv.questions:
                    rec: Dict[str, Any] = {
                        "system": system, "dataset": conv.dataset, "conversation_id": conv.conversation_id,
                        "question_id": q.question_id, "category": q.category, "question": q.question,
                        "gold": q.answer, "is_abstention": q.is_abstention,
                    }
                    try:
                        qr = adapter.query(q.question)
                        out_r = reader.answer(q.question, qr.memory)
                        g = judge.grade(q, out_r.text, abstained=out_r.abstained)
                        rec.update({
                            "prediction": out_r.text, "correct": bool(g.correct), "f1": round(g.f1, 4),
                            "method": g.method, "abstained": bool(out_r.abstained),
                            "abstention_expected": bool(g.abstention_expected),
                            "false_abstention": bool(g.false_abstention),
                            "context_tokens": qr.context_tokens, "memory_tokens": qr.memory_tokens,
                            "retrieval_latency_ms": round(qr.latency_ms, 3),
                            "engine_llm_tokens": qr.external_llm_tokens,
                            "reader_tokens": out_r.external_tokens, "judge_tokens": g.judge_tokens,
                            "note": g.note,
                        })
                        if q.answerable:
                            hit, trec = answer_recall(q.answer, qr.memory)
                            rec["gold_in_context"], rec["gold_token_recall"] = hit, round(trec, 4)
                        if args.keep_memory:
                            rec["memory"] = qr.memory
                    except Exception as err:  # one bad question must not kill the run
                        meta["errors"] += 1
                        rec.update({"prediction": ABSTAIN_TEXT, "correct": False, "f1": 0.0, "error": str(err)[:300],
                                    "abstention_expected": bool(q.is_abstention), "abstained": True,
                                    "false_abstention": False, "context_tokens": 0, "retrieval_latency_ms": 0.0})
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    done += 1
                    if done % 25 == 0:
                        acc = sum(1 for r in records if r["system"] == system and r["correct"]) / max(1, done)
                        print(f"  [{system}] {done} questions  running accuracy {100*acc:.1f}%  "
                              f"({time.time() - t_start:.0f}s elapsed)", flush=True)
                print(f"[{system}] conversation {ci}/{len(convs)} done ({conv.conversation_id}, {conv.n_turns} turns)", flush=True)
            adapter.close()
            meta["ingest"][system] = {
                "turns": ing["turns"], "failed_turns": ing["failed_turns"],
                "external_llm_tokens": ing["external_llm_tokens"],
                "ingest_ms_p50": round(percentile(ing["lat"], 50), 3),
                "ingest_ms_p95": round(percentile(ing["lat"], 95), 3),
            }
            if ing["failed_turns"]:
                warnings.append(f"{system}: {ing['failed_turns']} turns failed to ingest (see notes).")

    if meta.get("backend", "").startswith("hash-ngram"):
        warnings.append("H-CRAB ran on the hash-ngram FALLBACK encoder, not the ONNX model: numbers are not representative.")
    if meta["errors"]:
        warnings.append(f"{meta['errors']} questions errored and were scored incorrect.")
    _score_report(records, meta, out)
    print(f"\nwrote {out}/records.jsonl, report.json, report.md")
    print((out / "report.md").read_text(encoding="utf-8"))
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="locomo",
                    help="locomo | longmemeval_oracle | longmemeval_s | longmemeval_m")
    ap.add_argument("--systems", default="hcrab,bm25,recency", help="comma list: " + ",".join(sorted(REGISTRY)))
    ap.add_argument("--limit", type=int, default=40, help="total questions (ignored with --full)")
    ap.add_argument("--full", action="store_true", help="every question")
    ap.add_argument("--max-convs", type=int, default=0,
                    help="only the first N conversations (cheap smoke runs; ingest cost scales with this)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=1500, help="context token budget given to every system")
    ap.add_argument("--reader", choices=["auto", "extractive", "llm"], default="auto")
    ap.add_argument("--judge", choices=["auto", "deterministic", "llm"], default="auto")
    ap.add_argument("--transport", choices=["direct", "http"], default="direct", help="H-CRAB transport")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--keep-memory", action="store_true", help="store each compiled MEMORY block in records.jsonl")
    ap.add_argument("--out", default="")
    ap.add_argument("--rescore", action="store_true", help="rebuild reports from --out/records.jsonl")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
