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


#: Reference price (USD per 1,000,000 *external* LLM tokens) used to turn the
#: token accounting into an approximate dollar cost. Only meaningful for systems
#: that actually spend external tokens (H-CRAB spends 0). Overridable per run.
DEFAULT_PRICE_PER_1M_TOKENS = 0.0


def cost_per_1000_turns(
    *, turns: int, external_llm_tokens: int, price_per_1m_tokens: float = DEFAULT_PRICE_PER_1M_TOKENS
) -> Dict[str, float]:
    """External token/`USD` cost of **ingesting** 1000 turns.

    H-CRAB's headline claim is cost efficiency: it spends **0 external tokens**
    to ingest a turn, so its ``tokens_per_1000_turns`` is ``0``. A
    token-spending system (an LLM-compiler memory, a long-context stuffer that
    re-reads history) scales with the corpus. ``usd_per_1000_turns`` is that
    token count priced at ``price_per_1m_tokens`` (default 0 -> report tokens
    only; supply a price for a dollar figure).
    """
    n_turns = max(0, int(turns))
    tokens = max(0, int(external_llm_tokens))
    tokens_per_1k = (tokens * 1000.0 / n_turns) if n_turns else 0.0
    usd_per_1k = tokens_per_1k / 1_000_000.0 * float(price_per_1m_tokens)
    return {
        "turns": n_turns,
        "external_llm_tokens": tokens,
        "tokens_per_1000_turns": round(tokens_per_1k, 3),
        "usd_per_1000_turns": round(usd_per_1k, 6),
    }


def report_cost(meta: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per-system ingest cost, derived from ``meta['ingest']`` (rescore-safe)."""
    price = float(meta.get("price_per_1m_tokens") or 0.0)
    out: Dict[str, Dict[str, Any]] = {}
    for system, st in (meta.get("ingest") or {}).items():
        out[system] = cost_per_1000_turns(
            turns=int(st.get("turns", 0)),
            external_llm_tokens=int(st.get("external_llm_tokens", 0)),
            price_per_1m_tokens=price,
        )
    return out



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


def evidence_texts(conv: Any, question: Any) -> List[str]:
    """Texts of the turns that hold the answer (LoCoMo dia_ids; LongMemEval has_answer turns)."""
    ev = set(getattr(question, "evidence", None) or [])
    if not ev:
        return []
    out: List[str] = []
    for sess in conv.sessions:
        sid = getattr(sess, "session_id", "")
        for t in sess.turns:
            if (t.dia_id and t.dia_id in ev) or (getattr(t, "has_answer", False) and (t.session_id in ev or sid in ev)):
                if t.text:
                    out.append(t.text)
    return out


def evidence_hits(texts: Sequence[str], memory: str) -> Tuple[int, int]:
    """``(hit, total)``: how many evidence turns appear *verbatim* in the memory.

    Long turns may be truncated by a system, so a 100-char prefix also counts. A fact
    stored only as a paraphrase (a graph proposition) is a miss by design -- this
    measures whether the *source text* reached the reader.
    """
    m = normalize_answer(memory)
    hit = total = 0
    for t in texts:
        n = normalize_answer(t)
        if not n:
            continue
        total += 1
        if n in m or (len(n) > 120 and n[:100].rstrip() in m):
            hit += 1
    return hit, total


def summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate one system's records."""
    n = len(records)
    scored = [r for r in records if "correct" in r]   # retrieval-only runs have no verdicts
    correct = [1.0 if r.get("correct") else 0.0 for r in scored]
    lo, hi = bootstrap_ci(correct)
    with_ev = [r for r in records if r.get("evidence_n")]
    by_cat: Dict[str, Dict[str, Any]] = {}
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[str(r.get("category", "unknown"))].append(r)
    order = [c for c in CATEGORIES if c in groups] + sorted(c for c in groups if c not in CATEGORIES)
    for cat in order:
        rs = groups[cat]
        sc = [r for r in rs if "correct" in r]
        ev = [r for r in rs if r.get("evidence_n")]
        gc = [r for r in rs if "gold_in_context" in r]
        by_cat[cat] = {
            "n": len(rs),
            "accuracy": round(_mean([1.0 if r.get("correct") else 0.0 for r in sc]), 4) if sc else None,
            "f1": round(_mean([float(r.get("f1", 0.0)) for r in sc]), 4) if sc else None,
            "evidence_recall": round(_mean([float(r["evidence_recall"]) for r in ev]), 4) if ev else None,
            "gold_in_context": round(_mean([1.0 if r["gold_in_context"] else 0.0 for r in gc]), 4) if gc else None,
        }
    expected_abs = [r for r in records if r.get("abstention_expected")]
    answerable = [r for r in records if not r.get("abstention_expected")]
    with_ctx = [r for r in answerable if "gold_in_context" in r]
    q_lat = [float(r.get("retrieval_latency_ms", 0.0)) for r in records]
    return {
        "n": n,
        "accuracy": round(_mean(correct), 4) if scored else None,
        "accuracy_ci95": [round(lo, 4), round(hi, 4)] if scored else None,
        "f1": round(_mean([float(r.get("f1", 0.0)) for r in scored]), 4) if scored else None,
        "evidence_recall": round(_mean([float(r["evidence_recall"]) for r in with_ev]), 4) if with_ev else None,
        "evidence_all_rate": round(_mean([1.0 if r.get("evidence_all") else 0.0 for r in with_ev]), 4) if with_ev else None,
        "n_with_evidence": len(with_ev),
        "evidence_recall_ci95": [round(x, 4) for x in bootstrap_ci([float(r["evidence_recall"]) for r in with_ev])] if with_ev else None,
        "by_category": by_cat,
        "abstention_accuracy": round(_mean([1.0 if r.get("correct") else 0.0 for r in expected_abs if "correct" in r]), 4)
        if any("correct" in r for r in expected_abs) else None,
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


def paired_diff(a: List[Dict[str, Any]], b: List[Dict[str, Any]], *, metric: str = "correct",
                n_boot: int = 2000, seed: int = 0) -> Optional[Dict[str, Any]]:
    """Paired difference ``a - b`` of ``metric`` over the questions both systems have.

    ``metric`` may be boolean (``correct``, ``gold_in_context``) or a float in [0, 1]
    (``evidence_recall``). Questions lacking the metric on either side are skipped.
    """
    def vals(rs: List[Dict[str, Any]]) -> Dict[Tuple[str, str], float]:
        return {(r["conversation_id"], r["question_id"]): float(r[metric]) for r in rs
                if r.get(metric) is not None}

    ka, kb = vals(a), vals(b)
    keys = sorted(set(ka) & set(kb))
    if not keys:
        return None
    diffs = [ka[k] - kb[k] for k in keys]
    lo, hi = bootstrap_ci(diffs, n_boot=n_boot, seed=seed)
    return {
        "metric": metric,
        "n": len(keys),
        "diff": round(_mean(diffs), 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "significant": bool(lo > 0 or hi < 0),
        "a_better": int(sum(1 for d in diffs if d > 0)),
        "b_better": int(sum(1 for d in diffs if d < 0)),
    }


PAIRED_METRICS = ("evidence_recall", "gold_in_context", "correct")


def build_report(records_by_system: Dict[str, List[Dict[str, Any]]], meta: Dict[str, Any]) -> Dict[str, Any]:
    systems = {name: summarize(rs) for name, rs in records_by_system.items()}
    names = list(records_by_system)
    paired: Dict[str, Any] = {}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            for metric in PAIRED_METRICS:
                pd = paired_diff(records_by_system[x], records_by_system[y], metric=metric)
                if pd is not None:
                    paired[f"{metric}: {x} - {y}"] = pd
    return {"meta": meta, "systems": systems, "paired": paired, "cost": report_cost(meta)}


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
        "| system | n | accuracy (95% CI) | F1 | evidence recall (95% CI) | gold-in-context | abstain acc | false abstain | avg ctx tok | p50 / p95 query ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in systems.items():
        acc_ci = s["accuracy_ci95"]
        acc = "n/a" if acc_ci is None else f"{_pct(s['accuracy'])} ({_pct(acc_ci[0])}-{_pct(acc_ci[1])})"
        ev_ci = s.get("evidence_recall_ci95")
        ev = "n/a" if not ev_ci else f"{_pct(s['evidence_recall'])} ({_pct(ev_ci[0])}-{_pct(ev_ci[1])})"
        f1 = "n/a" if s["f1"] is None else f"{s['f1']:.3f}"
        out.append(
            f"| {name} | {s['n']} | {acc} | {f1} | {ev} | "
            f"{_pct(s.get('gold_in_context_rate'))} | {_pct(s['abstention_accuracy'])} | {_pct(s['false_abstention_rate'])} | "
            f"{s['avg_context_tokens']:.0f} | {s['query_latency_ms_p50']:.1f} / {s['query_latency_ms_p95']:.1f} |")
    cats: List[str] = []
    for s in systems.values():
        for c in s["by_category"]:
            if c not in cats:
                cats.append(c)
    for title, key in (("Evidence recall by category", "evidence_recall"), ("Accuracy by category", "accuracy")):
        if not any(c.get(key) is not None for s_ in systems.values() for c in s_["by_category"].values()):
            continue
        out += ["", f"## {title}", "", "| category | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
        for c in cats:
            cells = []
            for s_ in systems.values():
                cc = s_["by_category"].get(c)
                cells.append(f"{_pct(cc.get(key))} (n={cc['n']})" if cc and cc.get(key) is not None else "-")
            out.append(f"| {c} | " + " | ".join(cells) + " |")
    if report.get("paired"):
        out += ["", "## Paired difference (same questions, A - B)", "",
                "| metric | A vs B | n | diff | 95% CI | significant | A better / B better |", "|---|---|---|---|---|---|---|"]
        for k, p in report["paired"].items():
            metric, pair = k.split(": ", 1)
            out.append(f"| {metric} | {pair} | {p['n']} | {100*p['diff']:+.1f} pp | "
                       f"{100*p['ci95'][0]:+.1f} to {100*p['ci95'][1]:+.1f} | "
                       f"{'**yes**' if p['significant'] else 'no'} | {p['a_better']} / {p['b_better']} |")
    out += ["", "## Tokens", "", "| system | reader tokens | judge tokens | engine LLM tokens (query) |", "|---|---|---|---|"]
    for name, s in systems.items():
        out.append(f"| {name} | {s['reader_tokens_total']} | {s['judge_tokens_total']} | {s['engine_llm_tokens_query']} |")
    price = meta.get("price_per_1m_tokens")
    cost = report.get("cost") or {}
    if cost:
        out += ["", "## Cost (ingest)", "",
                "| system | turns ingested | external LLM tokens | tokens / 1000 turns | USD / 1000 turns |",
                "|---|---|---|---|---|"]
        for name in systems:
            c = cost.get(name)
            if not c:
                continue
            usd = f"${c['usd_per_1000_turns']:.4f}" if price else "n/a"
            out.append(f"| {name} | {c['turns']} | {c['external_llm_tokens']} | "
                       f"{c['tokens_per_1000_turns']:.1f} | {usd} |")
        if not price:
            out += ["", "> The USD column needs `--price-per-1m-tokens` (USD per 1M tokens); token columns are exact."]
    out.append("")
    return "\n".join(out)


__all__ = ["bootstrap_ci", "evidence_texts", "evidence_hits", "answer_recall", "summarize", "paired_diff",
           "build_report", "render_markdown", "cost_per_1000_turns", "report_cost",
           "DEFAULT_PRICE_PER_1M_TOKENS"]
