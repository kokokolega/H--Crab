"""Global configuration for the Neural H-CRAB engine.

The defaults are tuned for a *Core i5 + 16 GB RAM + SSD* class machine:

* ``cache_max_mb = 1024``  -> 1 GB byte-budgeted sparse LRU cache held in RAM.
* SQLite in ``WAL`` mode on an SSD for durable, concurrent, low-latency storage.
* ONNX INT8 / CPU execution with a bounded intra-op thread pool.

Every value can be overridden through an environment variable prefixed with
``HCRAB_`` (case-insensitive), e.g. ``HCRAB_CACHE_MAX_MB=512``.
"""

from __future__ import annotations

import os
import unicodedata
from dataclasses import asdict, dataclass, field
from math import ceil
from pathlib import Path
from typing import Any, Dict, List

# ``.../neural_hcrab/config/settings.py`` -> package root is ``.../neural_hcrab``
PACKAGE_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR: Path = PACKAGE_ROOT / "models"
DEFAULT_DB_PATH: Path = DEFAULT_MODELS_DIR / "hcrab.sqlite3"

ENV_PREFIX = "HCRAB_"


# --------------------------------------------------------------------------- #
# Language-agnostic token estimation
# --------------------------------------------------------------------------- #
def _is_spaceless_script(ch: str) -> bool:
    """Scripts that do not use an ASCII-space word delimiter.

    Determined purely from Unicode code points -- never from a word list.
    """
    cp = ord(ch)
    return (
        0x0E00 <= cp <= 0x0E7F  # Thai
        or 0x0E80 <= cp <= 0x0EFF  # Lao
        or 0x1000 <= cp <= 0x109F  # Myanmar
        or 0x1780 <= cp <= 0x17FF  # Khmer
        or 0x3040 <= cp <= 0x30FF  # Hiragana + Katakana
        or 0x3400 <= cp <= 0x4DBF  # CJK Ext-A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified
        or 0xAC00 <= cp <= 0xD7AF  # Hangul syllables
        or 0xF900 <= cp <= 0xFAFF  # CJK compatibility ideographs
    )


def estimate_token_count(text: str) -> int:
    """Conservative, language-agnostic token estimate.

    * Space-less scripts (CJK, Hangul, Thai, ...) cost ~1 token per character.
    * Alphabetic runs cost ``ceil(run_len / 3)`` (>= 1), which over-estimates
      for most BPE vocabularies so the context budget is never exceeded.
    * Punctuation / symbols cost a fraction of a token each.

    No language-specific word list is consulted; only Unicode general
    categories are used.
    """
    if not text:
        return 0
    units = 0.0
    run = 0

    def flush() -> None:
        nonlocal run, units
        if run:
            units += max(1.0, run / 3.0)
            run = 0

    for ch in text:
        if _is_spaceless_script(ch):
            flush()
            units += 1.0
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N", "M"):
            run += 1
        else:
            flush()
            if cat[0] in ("P", "S"):
                units += 0.5
    flush()
    return int(ceil(units))


# --------------------------------------------------------------------------- #
# Backend-matched cosine-threshold profiles
# --------------------------------------------------------------------------- #
# Dense multilingual sentence encoders (e5 / MiniLM family) place *unrelated*
# passages at a high, compressed cosine (~0.80-0.95) because their embedding
# space is anisotropic; the deterministic ``hash-ngram`` featurizer is
# near-orthogonal for unrelated surface forms (~0.0). A single hard-coded
# threshold cannot serve both, so the resolved profile is selected from the
# active backend name. The ``hash`` profile equals the dataclass defaults, so
# forcing the fallback backend reproduces the original behaviour exactly.
_THRESHOLD_PROFILES: Dict[str, Dict[str, float]] = {
    "hash": {
        "entity_merge_threshold": 0.62,
        "predicate_merge_threshold": 0.72,
        "nli_contradiction_threshold": 0.72,
        "nli_entailment_threshold": 0.80,
    },
    "neural": {
        "entity_merge_threshold": 0.90,
        "predicate_merge_threshold": 0.90,
        "nli_contradiction_threshold": 0.80,
        "nli_entailment_threshold": 0.85,
    },
}
_NEURAL_BACKENDS: frozenset = frozenset({"onnx-int8", "onnx", "torch-transformer", "torch"})


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass
class Settings:
    """Runtime configuration for the whole engine."""

    # -- storage ------------------------------------------------------------
    db_path: str = str(DEFAULT_DB_PATH)
    models_dir: str = str(DEFAULT_MODELS_DIR)
    # Read-only fallback directory consulted when ``models_dir`` does not hold a
    # trained head / encoder artifact. Lets a per-engine (e.g. temporary)
    # ``models_dir`` still discover globally trained weights.
    fallback_models_dir: str = str(DEFAULT_MODELS_DIR)
    sqlite_journal_mode: str = "WAL"
    sqlite_synchronous: str = "NORMAL"
    sqlite_busy_timeout_ms: int = 5000
    sqlite_cache_kib: int = -40000  # 40 MiB page cache
    sqlite_mmap_bytes: int = 268_435_456  # 256 MiB mmap window
    sqlite_temp_store: str = "MEMORY"

    # -- cache --------------------------------------------------------------
    cache_max_mb: int = 1024
    cache_probation_fraction: float = 0.25  # "sparse" 2Q-style probation segment
    cache_min_promote_hits: int = 2

    # -- context budget -----------------------------------------------------
    max_context_tokens: int = 1500
    context_zone_a_ratio: float = 0.30
    context_zone_b_ratio: float = 0.45
    context_zone_c_ratio: float = 0.25
    # Slice of the budget reserved for query-relevant raw turns (BM25 over the episode
    # log). Reserved *before* the zone split so lossy fact extraction on casual
    # dialogue can never crowd out the verbatim turn that holds the answer; any part
    # not used is returned to zones A/B/C.
    context_episode_ratio: float = 0.60
    # Dense lane for episodes: each turn gets a passage embedding at ingest and the
    # relevance lane fuses BM25 and dense rankings with reciprocal-rank fusion (RRF).
    # Lexical match alone misses paraphrase/morphology ("adopting dogs" vs "adopted a
    # dog"). Weight 0 disables the dense signal (exactly the BM25-only lane).
    context_episode_dense_weight: float = 0.0
    context_episode_rrf_k: int = 60
    context_episode_dense_topn: int = 50
    context_min_items_per_zone: int = 1
    # Minimum content-token overlap (Jaccard) between a query and a proposition
    # for the proposition to enter ZONE A. Keeps focused queries free of
    # unrelated current-state rows; safety-pinned facts bypass this gate.
    zone_a_relevance_floor: float = 0.20

    # -- perception / embeddings -------------------------------------------
    embedding_backend: str = "auto"  # auto | onnx | torch | hash
    embedding_dim: int = 384
    embedding_normalize: bool = True
    onnx_model_path: str = ""  # falls back to models_dir/encoder.int8.onnx
    onnx_tokenizer_path: str = ""  # falls back to models_dir/tokenizer.json
    onnx_intra_op_threads: int = min(4, os.cpu_count() or 1)
    onnx_inter_op_threads: int = 1
    onnx_batch_size: int = 16
    # Multilingual encoder artifacts. They are resolved from ``models_dir`` if
    # present, otherwise from a user-level cache populated on first use (or by
    # ``scripts/train_heads.py``). Defaults target ``intfloat/multilingual-e5-small``
    # exposed as an INT8 ONNX graph (384-d, CPU friendly), i.e. a *real* dense
    # multilingual encoder rather than the ``hash-ngram`` fallback.
    encoder_repo_id: str = "Xenova/multilingual-e5-small"
    encoder_onnx_filename: str = "onnx/model_int8.onnx"
    encoder_tokenizer_filename: str = "tokenizer.json"
    encoder_cache_dir: str = ""  # "" -> ~/.cache/neural_hcrab/encoder
    encoder_query_prefix: str = "query: "
    encoder_passage_prefix: str = "passage: "
    allow_model_download: bool = True
    hash_ngram_sizes: tuple = (2, 3, 4, 5)
    hash_seed: int = 0xC0FFEE

    # -- late chunking ------------------------------------------------------
    chunk_window: int = 4
    chunk_drift_k: float = 1.1
    chunk_min_units: int = 2
    chunk_max_units: int = 24

    # -- entity extraction --------------------------------------------------
    max_entities_per_turn: int = 24
    entity_salience_floor: float = 0.18
    entity_span_max_units: int = 5
    entity_merge_threshold: float = 0.62
    idf_smoothing: float = 1.0

    # -- relation / predicate canonicalization ------------------------------
    predicate_merge_threshold: float = 0.72
    predicate_centroid_learning_rate: float = 0.35
    # A predicate token is treated as *content-bearing* (and therefore a hard
    # barrier to embedding-based predicate fusing) when its corpus document
    # frequency is at or below this value. Purely a statistical signal -- no
    # stop-word list is used anywhere.
    predicate_content_df_max: int = 2

    # -- NLI / state machine -------------------------------------------------
    nli_contradiction_threshold: float = 0.72
    nli_entailment_threshold: float = 0.80
    default_relation_functional: bool = False

    # -- graph hygiene / admission gate -------------------------------------
    # The gate is structural + corpus-statistics based; function words are
    # *learned* from document frequency, never listed.
    hygiene_enabled: bool = True
    hygiene_min_docs: int = 4
    hygiene_function_word_df_ratio: float = 0.60
    hygiene_min_content_chars: int = 1
    hygiene_max_function_word_frac: float = 0.99
    # Cold-start prior: a *data file* (models/df_prior.json, built offline by
    # scripts/build_df_prior.py) consulted only while doc_count < hygiene_min_docs.
    hygiene_df_prior_enabled: bool = True
    hygiene_df_prior_zipf_threshold: float = 6.0
    hygiene_df_prior_always: bool = True
    # Divergent claims from different sources that are near-duplicates in
    # embedding space but disagree on the object -> retained as DISPUTED.
    claim_conflict_similarity: float = 0.62
    # A *composite* predicate (>= this many content tokens, i.e. it embeds a
    # clause / attributive phrase) asserted by two different subjects with
    # divergent objects is treated as competing attributed reports of one
    # underlying relation -> both retained DISPUTED. Light atomic predicates
    # ("lives in") stay independent facts for different subjects.
    claim_conflict_predicate_min_tokens: int = 3

    # -- safety pinning -----------------------------------------------------
    # Facts tagged ``safety_pinned`` are exempt from decay/eviction and are
    # always pinned into the compiled context within budget.
    safety_pin_enabled: bool = True

    # -- fail-closed ingestion ---------------------------------------------
    # Extractions at or below this confidence (or with no admissible
    # proposition) are stored PENDING with ``needs_reextraction=True`` instead
    # of being silently dropped.
    pending_low_confidence: float = 0.20

    # -- claim verification -------------------------------------------------
    verifier_enabled: bool = True
    verifier_support_threshold: float = 0.55

    # -- threshold calibration ----------------------------------------------
    # ``auto`` selects a cosine-threshold profile matched to the *resolved*
    # embedding backend (dense neural vocabularies occupy a compressed
    # similarity range, ``hash-ngram`` is near-orthogonal). ``manual`` keeps the
    # dataclass values verbatim.
    threshold_profile: str = "auto"  # auto | manual

    # -- heads ---------------------------------------------------------------
    cognitive_act_head_lite: str = "cognitive_act_head.json"
    cognitive_act_head_torch: str = "cognitive_act_head.pt"
    cognitive_act_head_onnx: str = "cognitive_act_head.onnx"
    entity_merge_head_lite: str = "entity_merge_head.json"

    # -- misc ----------------------------------------------------------------
    verbosity: int = 1
    zero_token_mode: bool = True  # hard guarantee: no external LLM calls

    # ------------------------------------------------------------------ #
    def ensure_dirs(self) -> None:
        Path(self.models_dir).mkdir(parents=True, exist_ok=True)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

    def model_file(self, name: str) -> str:
        return str(Path(self.models_dir) / name)

    def head_file(self, name: str) -> str:
        """Locate a trained head: ``models_dir`` first, then the fallback dir."""
        primary = Path(self.models_dir) / name
        if primary.exists():
            return str(primary)
        alt = Path(self.fallback_models_dir) / name
        if alt.exists():
            return str(alt)
        return str(primary)

    def encoder_cache_path(self) -> Path:
        if self.encoder_cache_dir:
            return Path(self.encoder_cache_dir)
        return Path.home() / ".cache" / "neural_hcrab" / "encoder"

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def apply_backend_profile(self, backend_name: str) -> str:
        """Calibrate cosine thresholds to the *resolved* embedding backend.

        No-op when ``threshold_profile`` is not ``auto``. Returns the name of
        the profile that was applied (``neural`` / ``hash``).
        """
        name = (backend_name or "").split(":")[0].strip().lower()
        profile = "neural" if name in _NEURAL_BACKENDS else "hash"
        if (self.threshold_profile or "auto").strip().lower() == "auto":
            for key, value in _THRESHOLD_PROFILES[profile].items():
                setattr(self, key, value)
        self.resolved_threshold_profile = profile
        return profile

    # ------------------------------------------------------------------ #
    @classmethod
    def from_env(cls, **overrides: Any) -> "Settings":
        """Build settings from defaults + ``HCRAB_*`` env vars + overrides."""
        s = cls()
        for f_name in s.as_dict():
            raw = os.environ.get(ENV_PREFIX + f_name.upper())
            if raw is None:
                continue
            current = getattr(s, f_name)
            try:
                if isinstance(current, bool):
                    setattr(s, f_name, raw.strip().lower() in ("1", "true", "yes", "on"))
                elif isinstance(current, int):
                    setattr(s, f_name, int(raw))
                elif isinstance(current, float):
                    setattr(s, f_name, float(raw))
                else:
                    setattr(s, f_name, raw)
            except (TypeError, ValueError):
                # Ignore malformed overrides; keep the tuned default.
                pass
        for k, v in overrides.items():
            if v is not None and hasattr(s, k):
                setattr(s, k, v)
        return s


_DEFAULT: Settings | None = None


def get_settings(**overrides: Any) -> Settings:
    """Return a process-wide settings singleton (creating it on first use)."""
    global _DEFAULT
    if _DEFAULT is None or overrides:
        base = _DEFAULT if _DEFAULT is not None else Settings()
        merged = base.as_dict()
        merged.update({k: v for k, v in overrides.items() if v is not None})
        _DEFAULT = Settings(**merged)
    return _DEFAULT
