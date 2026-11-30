"""``neural_hcrab.omni`` -- cross-cutting engine capabilities.

Submodules
----------
* :mod:`neural_hcrab.omni.graph_hygiene` -- structural, corpus-statistics based
  admission gate + key normalisation for the hypergraph.
* :mod:`neural_hcrab.omni.claim_support` -- evidence/quote/arithmetic/AST checks
  used to decide whether a generated claim is supported by the memory context.
* :mod:`neural_hcrab.omni.verifier` -- post-generation claim verifier that
  turns :mod:`claim_support` verdicts into a JSON-serialisable report.

Every heuristic here obeys the engine-wide invariant: **no language-specific
word lists**. Decisions are made from Unicode general categories, positional
structure and corpus document-frequency statistics (learned), never from a
hard-coded stop-word / pronoun / honorific table.
"""

from __future__ import annotations

__all__ = ["graph_hygiene", "claim_support", "verifier"]
