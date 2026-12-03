"""Benchmark CLI: run memory systems on LoCoMo / LongMemEval with one reader + judge.

Examples (from the repo root)::

    # offline smoke run, no API key, 3 systems on 40 LoCoMo questions
    python -m benchmarks.run_benchmark --dataset locomo --limit 40

    # real run: LLM reader + judge (set LLM_API_KEY / OPENROUTER_API_KEY first)
    python -m benchmarks.run_benchmark --dataset locomo --full --reader llm --judge llm

    # the harder LongMemEval split (downloads on first use)
    python -m benchmarks.run_benchmark --dataset longmemeval_s --limit 100 --reader llm --judge llm

    # tiny offline golden slice (Hinglish/spanish, knowledge-update, temporal,
    # abstention) with the long-context baseline and a priced cost column
    python -m benchmarks.run_benchmark --dataset golden --systems hcrab,bm25,recency,longcontext \
        --price-per-1m-tokens 0.15 --reader llm --judge llm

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
from benchmarks.http import set_rate_limit  # noqa: E402
from benchmarks.judge import Judge  # noqa: E402
from benchmarks.metrics import (answer_recall, build_report, evidence_hits, evidence_texts,  # noqa: E402
                                render_markdown)  # noqa: E402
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


def _hint(msg: str) -> str:
    """Plain-language next step for the usual provider failures."""
    m = msg.lower()
    if "503" in m or "unavailable" in m or "high demand" in m or "overloaded" in m:
        return "the provider is overloaded (retries exhausted): try again in a few minutes or use another model."
    if "429" in m or "rate limit" in m or "resource_exhausted" in m or "quota" in m and "exceeded" in m:
        return "rate limited / quota exceeded: wait a minute, lower --limit, or use a model with a higher quota."
    if "402" in m or "insufficient" in m or "credit" in m or "billing" in m:
        return "the account has no credit: add a small balance with the provider."
    if "401" in m or "403" in m or "user not found" in m or "api key" in m or "permission" in m:
        return "the key is rejected: re-copy the whole key (no spaces/quotes) and check it belongs to this provider."
    if "404" in m or "does not exist" in m or "no longer available" in m or "not found" in m:
        return ("the model name is not valid for this provider (read the message above for the suggested name). "
                "OpenAI: gpt-4o-mini; OpenRouter: openai/gpt-4o-mini.")
    if "getaddrinfo" in m or "network error" in m or "timed out" in m or "connection" in m:
        return "network problem: check internet / proxy / firewall / LLM_BASE_URL."
    return "see the provider message above."


def _preflight(reader, judge) -> None:
    """One tiny reader call and one tiny judge call *before* the slow ingest.

    Without this a bad key costs a full ingest (~1-2 min) and then marks every
    question as errored. Offline stubs make no network call and are skipped.
    """
    from benchmarks.datasets.schema import Question

    if not isinstance(reader, ExtractiveReader):
        try:
            out = reader.answer("What colour is the sky?", '- turn (1 May 2023) A: "The sky is blue."')
        except Exception as err:
            msg = str(err)[:400]
            print(f"\n[preflight FAILED] reader {reader.name}: {msg}\n  -> {_hint(msg)}", file=sys.stderr)
            raise SystemExit(2)
        print(f"[preflight ok] reader {reader.name} answered: {out.text[:60]!r}")
    if judge.uses_llm:
        try:
            judge.grade(Question(question_id="preflight", question="What colour is the sky?",
                                 answer="blue", category="single-hop"), "blue")
        except Exception as err:
            msg = str(err)[:400]
            print(f"\n[preflight FAILED] judge {judge.name}: {msg}\n  -> {_hint(msg)}", file=sys.stderr)
            raise SystemExit(2)
        print(f"[preflight ok] judge {judge.name}")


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
    args.out = str(out)
    rec_path = out / "records.jsonl"
    set_rate_limit(args.rpm)
    if args.episode_dense_weight is not None:
        from neural_hcrab.config.settings import get_settings

        get_settings().context_episode_dense_weight = float(args.episode_dense_weight)
    if args.episode_ratio is not None:
        # H-CRAB ablation: share of the budget reserved for query-relevant raw turns.
        from neural_hcrab.config.settings import get_settings

        get_settings().context_episode_ratio = float(args.episode_ratio)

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
    if args.retrieval_only:
        reader = judge = None  # no LLM, no verdicts: pure retrieval metrics
    else:
        reader = _make_reader(args.reader)
        judge = _make_judge(args.judge)
        if not args.skip_preflight:
            _preflight(reader, judge)
    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in systems:
        if s not in REGISTRY:
            raise SystemExit(f"unknown system {s!r}; choose from {sorted(REGISTRY)}")

    warnings: List[str] = []
    if args.retrieval_only:
        warnings.append("retrieval-only: no reader/judge. Evidence recall and gold-in-context measure whether the answer's "
                        "source text reached the context; they are NOT QA accuracy.")
    if isinstance(reader, ExtractiveReader):
        warnings.append("extractive STUB reader: scores are a lower bound on retrieval quality, not reader quality.")
    if judge is not None and not judge.uses_llm:
        warnings.append("deterministic judge (F1 >= 0.5): no semantic equivalence, paraphrases count as wrong.")
    if args.dataset == "longmemeval_oracle":
        warnings.append("longmemeval_oracle contains only evidence sessions (no haystack): it does not test retrieval. Use longmemeval_s.")
    if args.dataset == "golden":
        warnings.append("golden: tiny hand-authored starter slice (Hinglish/spanish, knowledge-update, temporal, "
                        "abstention). A regression smoke signal, not a leaderboard number.")
    if "longcontext" in systems:
        warnings.append("longcontext: deliberately ignores the shared token budget (whole history unless "
                        "--long-context-cap is set); its avg context tokens (and reader bill) are the point, not a bug.")

    meta: Dict[str, Any] = {
        "dataset": args.dataset, "n_questions": n_q, "n_conversations": len(convs), "seed": args.seed,
        "budget": args.budget, "reader": reader.name if reader else "none (retrieval-only)",
        "judge": judge.name if judge else "none (retrieval-only)", "systems": systems,
        "warnings": warnings, "ingest": {}, "errors": 0,
        "price_per_1m_tokens": args.price_per_1m_tokens,
        "episode_ratio": args.episode_ratio if args.episode_ratio is not None else "default",
        "episode_dense_weight": args.episode_dense_weight if args.episode_dense_weight is not None else "default",
    }

    records: List[Dict[str, Any]] = []
    t_start = time.time()
    with rec_path.open("w", encoding="utf-8") as fh:
        for system in systems:
            extra: Dict[str, Any] = {}
            if system == "hcrab":
                extra["transport"] = args.transport
            if system == "longcontext":
                extra["cap_tokens"] = args.long_context_cap
            adapter = build_adapter(system, max_context_tokens=args.budget, **extra)
            if not adapter.available():
                print(f"[skip] {system}: {adapter.unavailable_reason()}")
                continue
            ing = {"turns": 0, "failed_turns": 0, "external_llm_tokens": 0, "lat": []}
            done = 0
            consec_err, any_ok = 0, False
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
                        rec.update({
                            "abstention_expected": bool(q.is_abstention or not q.answerable),
                            "context_tokens": qr.context_tokens, "memory_tokens": qr.memory_tokens,
                            "retrieval_latency_ms": round(qr.latency_ms, 3),
                            "engine_llm_tokens": qr.external_llm_tokens,
                        })
                        if q.answerable:
                            hit, trec = answer_recall(q.answer, qr.memory)
                            rec["gold_in_context"], rec["gold_token_recall"] = hit, round(trec, 4)
                        ev = evidence_texts(conv, q)
                        if ev:
                            hits, total = evidence_hits(ev, qr.memory)
                            if total:
                                rec["evidence_n"], rec["evidence_recall"] = total, round(hits / total, 4)
                                rec["evidence_all"] = hits == total
                        if reader is not None:
                            out_r = reader.answer(q.question, qr.memory)
                            g = judge.grade(q, out_r.text, abstained=out_r.abstained)
                            rec.update({
                                "prediction": out_r.text, "correct": bool(g.correct), "f1": round(g.f1, 4),
                                "method": g.method, "abstained": bool(out_r.abstained),
                                "abstention_expected": bool(g.abstention_expected),
                                "false_abstention": bool(g.false_abstention),
                                "reader_tokens": out_r.external_tokens, "judge_tokens": g.judge_tokens,
                                "note": g.note,
                            })
                        if args.keep_memory:
                            rec["memory"] = qr.memory
                        any_ok, consec_err = True, 0
                    except Exception as err:  # one bad question must not kill the run
                        meta["errors"] += 1
                        consec_err += 1
                        if meta["errors"] == 1:
                            print(f"  [error] first failure ({system}): {str(err)[:300]}\n  -> {_hint(str(err))}",
                                  file=sys.stderr, flush=True)
                        rec.update({"error": str(err)[:300], "abstention_expected": bool(q.is_abstention),
                                    "context_tokens": 0, "retrieval_latency_ms": 0.0})
                        if reader is not None:
                            rec.update({"prediction": ABSTAIN_TEXT, "correct": False, "f1": 0.0,
                                        "abstained": True, "false_abstention": False})
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    if consec_err >= 5:
                        # Circuit breaker: a healthy run never fails 5 questions in a row. Stop instead of
                        # burning minutes of retries (e.g. an exhausted free-tier quota).
                        _score_report(records, {**meta, "warnings": warnings + [f"aborted after {consec_err} consecutive failures"]}, out)
                        raise SystemExit(f"aborted: {consec_err} consecutive failures in {system} "
                                         f"(last: {rec.get('error', '')[:200]}). Partial records: {rec_path}")
                    done += 1
                    if done % 25 == 0:
                        mine = [x for x in records if x["system"] == system]
                        if reader is not None:
                            acc = sum(1 for x in mine if x.get("correct")) / max(1, len(mine))
                            msg = f"running accuracy {100*acc:.1f}%"
                        else:
                            ev = [x["evidence_recall"] for x in mine if "evidence_recall" in x]
                            msg = f"running evidence recall {100*sum(ev)/max(1, len(ev)):.1f}%"
                        print(f"  [{system}] {done} questions  {msg}  ({time.time() - t_start:.0f}s elapsed)", flush=True)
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
                    help="locomo | longmemeval_oracle | longmemeval_s | longmemeval_m | golden")
    ap.add_argument("--systems", default="hcrab,bm25,recency",
                    help="comma list: " + ",".join(sorted(REGISTRY)))
    ap.add_argument("--limit", type=int, default=40, help="total questions (ignored with --full)")
    ap.add_argument("--full", action="store_true", help="every question")
    ap.add_argument("--max-convs", type=int, default=0,
                    help="only the first N conversations (cheap smoke runs; ingest cost scales with this)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=1500, help="context token budget given to every system")
    ap.add_argument("--episode-ratio", type=float, default=None,
                    help="H-CRAB ablation: budget share for query-relevant raw turns (default 0.6; 1.0 = turns only)")
    ap.add_argument("--episode-dense-weight", type=float, default=None,
                    help="H-CRAB ablation: weight of the dense ranking in the episode lane (0 = BM25 only, default 1)")
    ap.add_argument("--long-context-cap", type=int, default=0,
                    help="longcontext baseline: token cap on the stuffed history (0 = whole history, no cap)")
    ap.add_argument("--price-per-1m-tokens", type=float, default=0.0,
                    help="USD per 1M external tokens, to fill the USD / 1000 turns cost column (0 = tokens only)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="no reader/judge/API key: measure only whether the evidence reached the context")
    ap.add_argument("--reader", choices=["auto", "extractive", "llm"], default="auto")
    ap.add_argument("--judge", choices=["auto", "deterministic", "llm"], default="auto")
    ap.add_argument("--transport", choices=["direct", "http"], default="direct", help="H-CRAB transport")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--rpm", type=float, default=0.0,
                    help="cap LLM calls per minute across reader+judge (free tiers: try 8-10); 0 = off")
    ap.add_argument("--skip-preflight", action="store_true", help="skip the tiny reader/judge connectivity check")
    ap.add_argument("--keep-memory", action="store_true", help="store each compiled MEMORY block in records.jsonl")
    ap.add_argument("--out", default="")
    ap.add_argument("--rescore", action="store_true", help="rebuild reports from --out/records.jsonl")
    args = ap.parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print(f"\n[interrupted] records written so far: {args.out or 'benchmarks/results/...'}/records.jsonl\n"
              f"  partial report: python -m benchmarks.run_benchmark --rescore --out {args.out}", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
