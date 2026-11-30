"""Reproducible long-term-memory benchmark suite for Neural H-CRAB.

Evaluates the H-CRAB engine (direct API or the live daemon on
``http://127.0.0.1:8001``) against the standard public long-term memory
benchmarks **LoCoMo** and **LongMemEval**, using the same split, token budget,
reader settings and grading rubric a Mem0 / Zep head-to-head would use.

Layout
------
* :mod:`benchmarks.datasets`  -- dataset loaders + the unified schema.
* :mod:`benchmarks.adapters`  -- pluggable memory-system adapters.
* :mod:`benchmarks.readers`   -- reader LLM seam (temperature=0) + stub.
* :mod:`benchmarks.judge`     -- token-F1 + LLM-as-a-judge + abstention grading.
* :mod:`benchmarks.metrics`   -- aggregation + JSON/Markdown reporting.
* :mod:`benchmarks.run_benchmark` -- the CLI entry point.

Nothing here is part of the engine's runtime; the suite is a *consumer* of the
public API and never mutates engine internals.
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
