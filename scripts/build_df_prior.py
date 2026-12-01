"""Build ``neural_hcrab/models/df_prior.json`` (cold-start document-frequency prior).

Dev-time only. Requires ``pip install wordfreq``; the engine itself never imports it.

    python scripts/build_df_prior.py                 # default languages
    python scripts/build_df_prior.py --min-zipf 5.5 --top-n 2000

Output maps token -> Zipf frequency (max over languages). The gate compares it
against ``Settings.df_prior_zipf_threshold`` (default 6.0), so the file keeps
every token >= ``--min-zipf`` to let the threshold be tuned without a rebuild.

Coverage caveat: wordfreq has no romanised-Hinglish ("hai", "mera", "kya").
For the Indian-market target, build a second prior from real Hinglish chat logs
(same JSON shape) and merge it with ``--extra path.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Kept deliberately short: every extra language adds cross-language collisions
# (e.g. Indonesian "dan" == "and" would flag the given name "Dan"). Add more
# only for languages your users actually write.
DEFAULT_LANGS = ["en", "hi", "bn", "ta", "ur", "es", "ru", "ar", "he", "zh",
                 "fr", "de", "pt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="*", default=DEFAULT_LANGS)
    ap.add_argument("--top-n", type=int, default=2000)
    ap.add_argument("--min-zipf", type=float, default=5.5)
    ap.add_argument("--extra", default="", help="JSON {token: zipf} to merge (e.g. Hinglish)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1]
                                         / "neural_hcrab" / "models" / "df_prior.json"))
    a = ap.parse_args()
    try:
        from wordfreq import top_n_list, zipf_frequency
    except ImportError:
        print("pip install wordfreq  (dev-time dependency only)", file=sys.stderr)
        return 2
    tokens: dict = {}
    built: list = []
    for lang in a.langs:
        try:
            words = top_n_list(lang, a.top_n)
            scored = [(w, zipf_frequency(w, lang)) for w in words]
        except Exception as exc:  # unsupported language / missing optional tokenizer (ja, ko, zh)
            print(f"skip {lang}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        built.append(lang)
        for w, z in scored:
            if z >= a.min_zipf:
                tokens[w] = max(tokens.get(w, 0.0), round(z, 2))
    if a.extra:
        for k, v in json.loads(Path(a.extra).read_text(encoding="utf-8")).items():
            tokens[k] = max(tokens.get(k, 0.0), float(v))
    out = {"version": 1, "source": "wordfreq", "scale": "zipf", "min_zipf": a.min_zipf,
           "langs": built, "tokens": dict(sorted(tokens.items()))}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"wrote {a.out}: {len(tokens)} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
