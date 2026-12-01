"""Aggregation + reporting for benchmark records.

One *record* per (system, question) -- a plain dict produced by
:mod:`benchmarks.run_benchmark`. Everything here is a pure function of those
records, so a saved ``records.jsonl`` can be re-scored without re-running.

Small samples are the norm for LLM-graded benchmarks, so overall accuracy comes
with a bootstrap 95% CI and head-to-head comparisons are **paired** (same
questions) with their own CI. A difference whose CI spans 0 is not a result.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .adapters.base import percentile
from .datasets.schema import CATEGORIES
from .judge import normalize_answer


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean (deterministic for a given seed)."""
    vals = list(values)
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return float(lo), float(hi)


def answer_recall(gold: str, memory: str) -> Tuple[bool, float]:
    """Reader-independent retrieval proxy: is the gold answer *in the context*?

    Returns ``(hit, token_recall)``. ``hit`` is True when the normalised gold
    string appears verbatim in the normalised memory; ``token_recall`` is the
    fraction of distinct gold tokens present. A proxy only: a fact the system
    stored in a different surface form (a reformatted date) counts as a miss.
    """
    g = normalize_answer(gold)
    if not g:
        return False, 0.0
    m = normalize_answer(memory)
    mtoks = set(m.split())
    gtoks = list(dict.fromkeys(g.split()))
    recall = sum(1 for t in gtoks if t in mtoks) / float(len(gtoks))
    return (g in m), float(recall)


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate one system's records."""
    n = len(records)
    correct = [1.0 if r.get("correct") else 0.0 for r in records]
    lo, hi = bootstrap_ci(correct)
    by_cat: Dict[str, Dict[str, Any]] = {}
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[str(r.get("category", "unknown"))].append(r)
    order = [c for c in CATEGORIES if c in groups] + sorted(c for c in groups if c not in CATEGORIES)
    for cat in order:
        rs = groups[cat]
        by_cat[cat] = {
            "n": len(rs),
            "accuracy": round(_mean([1.0 if r.get("correct") else 0.0 for r in rs]), 4),
            "f1": round(_mean([float(r.get("f1", 0.0)) for r in rs]), 4),
        }
    expected_abs = [r for r in records if r.get("abstention_expected")]
    answerable = [r for r in records if not r.get("abstention_expected")]
    with_ctx = [r for r in answerable if "gold_in_context" in r]
    q_lat = [float(r.get("retrieval_latency_ms", 0.0)) for r in records]
    return {
        "n": n,
        "accuracy": round(_mean(correct), 4),
        "accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "f1": round(_mean([float(r.get("f1", 0.0)) for r in records]), 4),
        "by_category": by_cat,
        "abstention_accuracy": round(_mean([1.0 if r.get("correct") else 0.0 for r in expected_abs]), 4)
        if expected_abs else None,
        "n_abstention_questions": len(expected_abs),
        "false_abstention_rate": round(_mean([1.0 if r.get("false_abstention") else 0.0 for r in answerable]), 4)
        if answerable else None,
        "gold_in_context_rate": round(_mean([1.0 if r["gold_in_context"] else 0.0 for r in with_ctx]), 4)
        if with_ctx else None,
        "gold_token_recall": round(_mean([float(r["gold_token_recall"]) for r in with_ctx]), 4)
        if with_ctx else None,
        "avg_context_tokens": round(_mean([float(r.get("context_tokens", 0)) for r in records]), 1),
        "query_latency_ms_p50": round(percentile(q_lat, 50), 2),
        "query_latency_ms_p95": round(percentile(q_lat, 95), 2),
        "reader_tokens_total": int(sum(int(r.get("reader_tokens", 0)) for r in records)),
        "judge_tokens_total": int(sum(int(r.get("judge_tokens", 0)) for r in records)),
        "engine_llm_tokens_query": int(sum(int(r.get("engine_llm_tokens", 0)) for r in records)),
    }


def paired_diff(a: List[Dict[str, Any]], b: List[Dict[str, Any]], *, n_boot: int = 2000,
                seed: int = 0) -> Optional[Dict[str, Any]]:
    """Paired accuracy difference ``a - b`` over the questions both answered."""
    ka = {(r["conversation_id"], r["question_id"]): 1.0 if r.get("correct") else 0.0 for r in a}
    kb = {(r["conversation_id"], r["question_id"]): 1.0 if r.get("correct") else 0.0 for r in b}
    keys = sorted(set(ka) & set(kb))
    if not keys:
        return None
    diffs = [ka[k] - kb[k] for k in keys]
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    return {
        "n": len(keys),
        "diff": round(_mean(diffs), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "significant": bool(lo > 0 or hi < 0),
        "a_only_correct": int(sum(1 for d in diffs if d > 0)),
        "b_only_correct": int(sum(1 for d in diffs if d < 0)),
    }


def build_report(records_by_system: Dict[str, List[Dict[str, Any]]], meta: Dict[str, Any]) -> Dict[str, Any]:
    systems = {name: summarize(rs) for name, rs in records_by_system.items()}
    names = list(records_by_system)
    paired: Dict[str, Any] = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            pd = paired_diff(records_by_system[x], records_by_system[y])
            if pd is not None:
                paired[f"{x} - {y}"] = pd
    return {"meta": meta, "systems": systems, "paired": paired}


def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{100.0 * x:.1f}%"


def render_markdown(report: Dict[str, Any]) -> str:
    meta, systems = report["meta"], report["systems"]
    out: List[str] = ["# Memory benchmark report", ""]
    for w in meta.get("warnings", []):
        out.append(f"> **WARNING:** {w}")
    if meta.get("warnings"):
        out.append("")
    out += [
        f"- dataset: `{meta.get('dataset')}`  questions: {meta.get('n_questions')}  seed: {meta.get('seed')}",
        f"- context budget: {meta.get('budget')} tokens  reader: `{meta.get('reader')}`  judge: `{meta.get('judge')}`",
        f"- H-CRAB embedding backend: `{meta.get('backend', 'n/a')}`",
        "", "## Overall", "",
        "| system | n | accuracy (95% CI) | F1 | gold-in-context | abstain acc | false abstain | avg ctx tok | p50 / p95 query ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in systems.items():
        lo, hi = s["accuracy_ci95"]
        out.append(
            f"| {name} | {s['n']} | {_pct(s['accuracy'])} ({_pct(lo)}-{_pct(hi)}) | {s['f1']:.3f} | "
            f"{_pct(s.get('gold_in_context_rate'))} | {_pct(s['abstention_accuracy'])} | {_pct(s['false_abstention_rate'])} | "
            f"{s['avg_context_tokens']:.0f} | {s['query_latency_ms_p50']:.1f} / {s['query_latency_ms_p95']:.1f} |")
    cats: List[str] = []
    for s in systems.values():
        for c in s["by_category"]:
            if c not in cats:
                cats.append(c)
    out += ["", "## Accuracy by category", "", "| category | " + " | ".join(systems) + " |",
            "|---|" + "---|" * len(systems)]
    for c in cats:
        cells = []
        for s in systems.values():
            cc = s["by_category"].get(c)
            cells.append(f"{_pct(cc['accuracy'])} (n={cc['n']})" if cc else "-")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    if report.get("paired"):
        out += ["", "## Paired accuracy difference (same questions)", "",
                "| comparison | n | diff | 95% CI | significant | A-only / B-only correct |", "|---|---|---|---|---|---|"]
        for k, p in report["paired"].items():
            out.append(f"| {k} | {p['n']} | {100*p['diff']:+.1f} pp | {100*p['ci95'][0]:+.1f} to {100*p['ci95'][1]:+.1f} | "
                       f"{'yes' if p['significant'] else 'no'} | {p['a_only_correct']} / {p['b_only_correct']} |")
    out += ["", "## Tokens", "", "| system | reader tokens | judge tokens | engine LLM tokens (query) |", "|---|---|---|---|"]
    for name, s in systems.items():
        out.append(f"| {name} | {s['reader_tokens_total']} | {s['judge_tokens_total']} | {s['engine_llm_tokens_query']} |")
    out.append("")
    return "\n".join(out)


__all__ = ["bootstrap_ci", "answer_recall", "summarize", "paired_diff", "build_report", "render_markdown"]
