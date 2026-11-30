"""Perception layer for Neural H-CRAB.

Responsibilities
----------------
1. **Unicode-only tokenization** -- segmentation is driven purely by Unicode
   general categories and code-point ranges. There is *no* English/Hinglish/
   Tamil/Hebrew/Russian/Chinese stop-word list, pronoun map, honorific list or
   capitalization regex anywhere in this module.
2. **Multilingual embeddings** -- a pluggable backend cascade:
   ``ONNX INT8`` -> ``PyTorch`` -> deterministic ``HashedNgramBackend``.
3. **Late chunking** -- token embeddings are contextualised with a windowed
   attention pool *before* chunk boundaries are chosen, so every chunk vector
   carries whole-utterance context (the late-chunking property).
4. **Trainable heads** -- ``CognitiveActHead`` (speech-act / polarity / modality)
   and ``EntityMergeScorer`` (entity resolution), both PyTorch modules with a
   dependency-free linear fallback so the engine runs on a bare CPU.
5. **AST code parser** -- structural parsing of embedded code fenced blocks.
"""

from __future__ import annotations

import ast
import json
import math
import struct
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..config.settings import Settings, estimate_token_count
from .schemas import ACTS, EntitySpan

# --------------------------------------------------------------------------- #
# Vector helpers (pure Python; no numpy required)
# --------------------------------------------------------------------------- #
Vector = List[float]


def l2_normalize(v: Vector) -> Vector:
    n = math.sqrt(sum(x * x for x in v))
    if n <= 1e-12:
        return v
    return [x / n for x in v]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) != len(b):
        m = min(len(a), len(b))
        a, b = a[:m], b[:m]
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / math.sqrt(na * nb)


def mean_vec(vectors: Sequence[Sequence[float]], dim: int = 0) -> Vector:
    vectors = [v for v in vectors if v]
    if not vectors:
        return [0.0] * dim
    d = dim or len(vectors[0])
    acc = [0.0] * d
    for v in vectors:
        for i in range(min(d, len(v))):
            acc[i] += v[i]
    return [x / len(vectors) for x in acc]


def vec_to_bytes(v: Sequence[float]) -> bytes:
    return struct.pack("<%df" % len(v), *v)


def bytes_to_vec(b: bytes) -> Vector:
    if not b:
        return []
    n = len(b) // 4
    return list(struct.unpack("<%df" % n, b[: n * 4]))


def char_ngrams(text: str, n: int = 3) -> set:
    t = text if len(text) >= n else text
    return {t[i : i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


# --------------------------------------------------------------------------- #
# Unicode-only tokenizer
# --------------------------------------------------------------------------- #
TERMINAL_PUNCT: frozenset = frozenset(
    {".", "!", "?", "\u3002", "\uff01", "\uff1f", "\u061f", "\u0964", "\u0965",
     "\u2026", "\u203d", "\u2047", "\u2048", "\u2049", "\n"}
)
CLAUSE_PUNCT: frozenset = frozenset({",", ";", ":", "\uff0c", "\uff1b", "\uff1a",
                                      "\u2014", "\u2013", "(", ")", "[", "]", "{", "}"})

_SCRIPT_RANGES: Tuple[Tuple[int, int, str], ...] = (
    (0x0041, 0x024F, "latin"),
    (0x0250, 0x02AF, "latin"),
    (0x1E00, 0x1EFF, "latin"),
    (0x0370, 0x03FF, "greek"),
    (0x0400, 0x052F, "cyrillic"),
    (0x0530, 0x058F, "armenian"),
    (0x0590, 0x05FF, "hebrew"),
    (0x0600, 0x06FF, "arabic"),
    (0x0750, 0x077F, "arabic"),
    (0x0900, 0x097F, "devanagari"),
    (0x0980, 0x09FF, "bengali"),
    (0x0A00, 0x0A7F, "gurmukhi"),
    (0x0A80, 0x0AFF, "gujarati"),
    (0x0B00, 0x0B7F, "oriya"),
    (0x0B80, 0x0BFF, "tamil"),
    (0x0C00, 0x0C7F, "telugu"),
    (0x0C80, 0x0CFF, "kannada"),
    (0x0D00, 0x0D7F, "malayalam"),
    (0x0E00, 0x0E7F, "thai"),
    (0x0E80, 0x0EFF, "lao"),
    (0x1000, 0x109F, "myanmar"),
    (0x1780, 0x17FF, "khmer"),
    (0x3040, 0x309F, "kana"),
    (0x30A0, 0x30FF, "kana"),
    (0x3400, 0x4DBF, "han"),
    (0x4E00, 0x9FFF, "han"),
    (0xAC00, 0xD7AF, "hangul"),
    (0xF900, 0xFAFF, "han"),
)


def script_of(ch: str) -> str:
    """Coarse script bucket for a character (Unicode ranges only)."""
    cp = ord(ch)
    if ch.isdigit():
        return "digit"
    for lo, hi, name in _SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    cat = unicodedata.category(ch)
    if cat[0] == "L":
        return "other_letter"
    if cat[0] == "N":
        return "digit"
    if cat[0] == "P":
        return "punct"
    if cat[0] == "S":
        return "symbol"
    return "other"


def normalize_text(text: str) -> str:
    """Unicode NFKC + casefold. Script-agnostic, no language rules."""
    return unicodedata.normalize("NFKC", text).casefold()


@dataclass
class Token:
    text: str
    start: int
    end: int
    kind: str  # "word" | "char" | "punct"
    script: str
    norm: str = ""

    def __post_init__(self) -> None:
        if not self.norm:
            self.norm = normalize_text(self.text)


def tokenize(text: str) -> List[Token]:
    """Unicode-category tokenizer with character offsets.

    * ``word``  -- maximal runs of letters / digits / combining marks.
    * ``char``  -- one token per character for space-less scripts (Han, Kana,
      Hangul, Thai, ...) so downstream pooling still works.
    * ``punct`` -- a single punctuation / symbol character.
    """
    tokens: List[Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        cat = unicodedata.category(ch)
        script = script_of(ch)
        if cat[0] in ("L", "N"):
            if script in ("han", "kana", "hangul", "thai", "lao", "khmer", "myanmar"):
                tokens.append(Token(ch, i, i + 1, "char", script))
                i += 1
                continue
            j = i + 1
            while j < n:
                c2 = unicodedata.category(text[j])
                if c2[0] in ("L", "N") and script_of(text[j]) == script:
                    j += 1
                elif c2[0] == "M":
                    j += 1
                else:
                    break
            tokens.append(Token(text[i:j], i, j, "word", script))
            i = j
            continue
        if cat[0] == "M":  # stray combining mark
            j = i + 1
            while j < n and unicodedata.category(text[j])[0] == "M":
                j += 1
            tokens.append(Token(text[i:j], i, j, "word", script))
            i = j
            continue
        if cat[0] in ("P", "S"):
            tokens.append(Token(ch, i, i + 1, "punct", script))
            i += 1
            continue
        # whitespace / control / format -> skipped, offsets preserved by gaps
        i += 1
    return tokens


def split_sentences(tokens: Sequence[Token]) -> List[Tuple[int, int]]:
    """Return index ranges ``[start, end)`` over ``tokens`` per sentence.

    Boundaries are detected from terminal punctuation code points only.
    """
    if not tokens:
        return []
    spans: List[Tuple[int, int]] = []
    start = 0
    for idx, tok in enumerate(tokens):
        if tok.kind == "punct" and tok.text in TERMINAL_PUNCT:
            spans.append((start, idx + 1))
            start = idx + 1
    if start < len(tokens):
        spans.append((start, len(tokens)))
    return [s for s in spans if any(t.kind in ("word", "char") for t in tokens[s[0] : s[1]])] or [
        (0, len(tokens))
    ]


# --------------------------------------------------------------------------- #
# Embedding backends
# --------------------------------------------------------------------------- #
class EmbeddingBackend:
    """Interface every encoder must implement.

    ``mode`` selects the retrieval *role* of the text. Dense asymmetric encoders
    (E5) prepend ``"query: "`` / ``"passage: "``; the deterministic fallback
    ignores it, so the interface stays backend-agnostic.
    """

    name: str = "base"
    dim: int = 384

    def encode(self, texts: Sequence[str], mode: str = "passage") -> List[Vector]:  # pragma: no cover
        raise NotImplementedError

    def encode_one(self, text: str, mode: str = "passage") -> Vector:
        return self.encode([text], mode=mode)[0]


def _hash32(s: str, seed: int) -> int:
    return zlib.crc32(s.encode("utf-8"), seed) & 0xFFFFFFFF


class HashedNgramBackend(EmbeddingBackend):
    """Deterministic, dependency-free, script-agnostic featurizer.

    Multi-scale signed feature hashing over

    * word unigrams / bigrams, and
    * character n-grams (2..5) of the whole utterance,

    followed by sub-linear term-frequency scaling and L2 normalisation. This is
    *not* semantic like a transformer, but it is fully multilingual, needs zero
    network access and zero tokens -- it keeps the engine runnable offline.
    """

    def __init__(self, dim: int = 384, ngram_sizes: Sequence[int] = (2, 3, 4, 5),
                 seed: int = 0xC0FFEE, max_chars: int = 512) -> None:
        self.name = "hash-ngram"
        self.dim = int(dim)
        self.ngram_sizes = tuple(ngram_sizes)
        self.seed = seed
        self.max_chars = max_chars

    def _features(self, text: str) -> Counter:
        norm = normalize_text(text)
        feats: Counter = Counter()
        words = [t.norm for t in tokenize(norm) if t.kind in ("word", "char")]
        for w in words:
            feats["w:" + w] += 1.0
        for a, b in zip(words, words[1:]):
            feats["b:" + a + "\x00" + b] += 1.0
        s = norm[: self.max_chars]
        for n in self.ngram_sizes:
            if len(s) < n:
                continue
            for i in range(len(s) - n + 1):
                feats["c%d:" % n + s[i : i + n]] += 1.0
        return feats

    def encode(self, texts: Sequence[str], mode: str = "passage") -> List[Vector]:
        out: List[Vector] = []
        d = self.dim
        for text in texts:
            v = [0.0] * d
            for key, cnt in self._features(text).items():
                h = _hash32(key, self.seed)
                idx = h % d
                sign = 1.0 if (_hash32(key, self.seed ^ 0x9E3779B9) & 1) else -1.0
                v[idx] += sign * (1.0 + math.log(cnt))
            out.append(l2_normalize(v))
        return out


class OnnxEncoderBackend(EmbeddingBackend):
    """ONNX INT8 multilingual sentence encoder (CPU, bounded thread pool).

    Artifacts are resolved in order: explicit settings paths -> ``models_dir``
    -> a user-level cache (``~/.cache/neural_hcrab/encoder``) which is populated
    on first use via ``huggingface_hub`` when ``allow_model_download`` is set.
    The default graph is ``intfloat/multilingual-e5-small`` exposed as INT8 ONNX
    (384-d), a compact multilingual model well suited to a Core i5 / 16 GB box.
    """

    name = "onnx-int8"

    def __init__(self, settings: Settings) -> None:
        try:
            import numpy as np  # noqa: F401
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(f"onnxruntime/numpy unavailable: {exc}") from exc

        model_path, tok_path = self._resolve_artifacts(settings)
        if not model_path or not tok_path:
            raise RuntimeError("ONNX encoder artifacts not found")

        self._np = np
        self._query_prefix = settings.encoder_query_prefix or ""
        self._passage_prefix = settings.encoder_passage_prefix or ""
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(settings.onnx_intra_op_threads))
        so.inter_op_num_threads = max(1, int(settings.onnx_inter_op_threads))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._sess.get_inputs()}
        self._batch = max(1, int(settings.onnx_batch_size))
        self._tokenizer = self._load_tokenizer(tok_path)
        self.dim = self._infer_dim(settings)

    # -- artifact resolution ----------------------------------------------- #
    @staticmethod
    def _resolve_artifacts(settings: Settings) -> Tuple[str, str]:
        """Return ``(model_path, tokenizer_path)`` or ``("", "")`` if missing."""
        model_candidates: List[str] = []
        if settings.onnx_model_path:
            model_candidates.append(settings.onnx_model_path)
        model_candidates.append(settings.model_file(Path(settings.encoder_onnx_filename).name))
        model_candidates.append(settings.model_file("encoder.int8.onnx"))

        tok_candidates: List[str] = []
        if settings.onnx_tokenizer_path:
            tok_candidates.append(settings.onnx_tokenizer_path)
        tok_candidates.append(settings.model_file("tokenizer.json"))

        cache_dir = settings.encoder_cache_path()
        cache_model = cache_dir / settings.encoder_onnx_filename
        cache_tok = cache_dir / settings.encoder_tokenizer_filename

        # Try local locations first.
        model_path = next((p for p in model_candidates if Path(p).exists()), "")
        tok_path = next((p for p in tok_candidates if Path(p).exists()), "")
        if not model_path and cache_model.exists():
            model_path = str(cache_model)
        if not tok_path and cache_tok.exists():
            tok_path = str(cache_tok)
        if model_path and tok_path:
            return model_path, tok_path

        # Populate the user-level cache on demand (no language-specific assets).
        if settings.allow_model_download:
            try:
                from huggingface_hub import hf_hub_download  # type: ignore

                if not model_path:
                    model_path = hf_hub_download(
                        settings.encoder_repo_id,
                        settings.encoder_onnx_filename,
                        local_dir=str(cache_dir),
                    )
                if not tok_path:
                    tok_path = hf_hub_download(
                        settings.encoder_repo_id,
                        settings.encoder_tokenizer_filename,
                        local_dir=str(cache_dir),
                    )
            except Exception:
                pass
        return (model_path, tok_path) if (model_path and tok_path) else ("", "")

    @staticmethod
    def _load_tokenizer(tok_path: str):
        from tokenizers import Tokenizer  # type: ignore

        return Tokenizer.from_file(tok_path)

    def _infer_dim(self, settings: Settings) -> int:
        try:
            feed, _ = self._tensors(["probe"], mode="passage")
            out = self._sess.run(None, feed)
            return int(out[0].shape[-1])
        except Exception:
            return settings.embedding_dim

    def _apply_prefix(self, text: str, mode: str) -> str:
        prefix = self._query_prefix if mode == "query" else self._passage_prefix
        return prefix + text if prefix else text

    def _tensors(self, texts: Sequence[str], mode: str = "passage") -> Tuple[Dict[str, Any], Any]:
        np = self._np
        encs = [self._tokenizer.encode(self._apply_prefix(t, mode)) for t in texts]
        maxlen = max((len(e.ids) for e in encs), default=1)
        ids = np.zeros((len(encs), maxlen), dtype=np.int64)
        mask = np.zeros((len(encs), maxlen), dtype=np.int64)
        for r, e in enumerate(encs):
            special = getattr(e, "special_tokens_mask", None)
            for c, tid in enumerate(e.ids):
                ids[r, c] = tid
                mask[r, c] = 0 if (special is not None and special[c]) else 1
        feed: Dict[str, Any] = {}
        if "input_ids" in self._inputs:
            feed["input_ids"] = ids
        if "attention_mask" in self._inputs:
            feed["attention_mask"] = mask
        if "token_type_ids" in self._inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        return feed, mask

    def encode(self, texts: Sequence[str], mode: str = "passage") -> List[Vector]:
        np = self._np
        texts = list(texts)
        out: List[Vector] = []
        for i in range(0, len(texts), self._batch):
            chunk = texts[i : i + self._batch]
            feed, mask = self._tensors(chunk, mode=mode)
            hidden = self._sess.run(None, feed)[0]
            m = mask[..., None]
            summed = (hidden * m).sum(axis=1)
            counts = np.clip(m.sum(axis=1), 1, None)
            pooled = summed / counts
            for row in pooled:
                out.append(l2_normalize([float(x) for x in row]))
        return out


class TorchEncoderBackend(EmbeddingBackend):
    """PyTorch / transformers multilingual encoder (CPU)."""

    name = "torch-transformer"

    def __init__(self, settings: Settings) -> None:
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoTokenizer  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(f"torch/transformers unavailable: {exc}") from exc
        import torch

        model_dir = settings.model_file("encoder_torch")
        if not Path(model_dir).exists():
            raise RuntimeError("torch encoder directory not found")
        torch.set_num_threads(max(1, int(settings.onnx_intra_op_threads)))
        self._torch = torch
        self._query_prefix = settings.encoder_query_prefix or ""
        self._passage_prefix = settings.encoder_passage_prefix or ""
        self._tok = AutoTokenizer.from_pretrained(model_dir)
        self._model = AutoModel.from_pretrained(model_dir).eval()
        self.dim = int(self._model.config.hidden_size)
        self._batch = max(1, int(settings.onnx_batch_size))

    def encode(self, texts: Sequence[str], mode: str = "passage") -> List[Vector]:
        torch = self._torch
        prefix = self._query_prefix if mode == "query" else self._passage_prefix
        chunk_texts = [prefix + t if prefix else t for t in texts]
        out: List[Vector] = []
        for i in range(0, len(chunk_texts), self._batch):
            chunk = chunk_texts[i : i + self._batch]
            batch = self._tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                hidden = self._model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out.extend([[float(x) for x in row] for row in pooled])
        return out


def get_embedding_backend(settings: Settings) -> EmbeddingBackend:
    """Resolve the best available encoder, degrading gracefully to hashing."""
    want = (settings.embedding_backend or "auto").lower()
    candidates: List[Callable[[], EmbeddingBackend]] = []
    if want in ("auto", "onnx"):
        candidates.append(lambda: OnnxEncoderBackend(settings))
    if want in ("auto", "torch"):
        candidates.append(lambda: TorchEncoderBackend(settings))
    if want in ("auto", "onnx", "torch", "hash"):
        candidates.append(
            lambda: HashedNgramBackend(
                dim=settings.embedding_dim,
                ngram_sizes=settings.hash_ngram_sizes,
                seed=settings.hash_seed,
            )
        )
    last_err: Optional[Exception] = None
    for factory in candidates:
        try:
            return factory()
        except Exception as exc:  # pragma: no cover - depends on optional deps
            last_err = exc
            continue
    raise RuntimeError(f"no embedding backend available: {last_err}")


# --------------------------------------------------------------------------- #
# Late chunking
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    index: int
    token_ids: List[int]
    char_start: int
    char_end: int
    surface: str
    embedding: Vector


class LateChunker:
    """Contextualise *then* segment (late chunking)."""

    def __init__(self, settings: Settings) -> None:
        self.window = settings.chunk_window
        self.drift_k = settings.chunk_drift_k
        self.min_units = settings.chunk_min_units
        self.max_units = settings.chunk_max_units
        self.temperature = 0.15

    def contextualize(self, embeds: Sequence[Vector]) -> List[Vector]:
        n = len(embeds)
        if n <= 1:
            return [list(e) for e in embeds]
        w = self.window
        out: List[Vector] = []
        for i in range(n):
            lo, hi = max(0, i - w), min(n, i + w + 1)
            sims = [cosine(embeds[i], embeds[j]) for j in range(lo, hi)]
            m = max(sims)
            exps = [math.exp((s - m) / self.temperature) for s in sims]
            total = sum(exps) or 1.0
            d = len(embeds[i])
            acc = [0.0] * d
            for k, j in enumerate(range(lo, hi)):
                wt = exps[k] / total
                ej = embeds[j]
                for t in range(min(d, len(ej))):
                    acc[t] += wt * ej[t]
            out.append(l2_normalize(acc))
        return out

    def segment(self, tokens: Sequence[Token], ctx: Sequence[Vector]) -> List[Chunk]:
        n = len(tokens)
        if n == 0:
            return []
        drift = [0.0] * n
        for i in range(1, n):
            drift[i] = 1.0 - cosine(ctx[i - 1], ctx[i])
        mean = sum(drift) / n
        var = sum((d - mean) ** 2 for d in drift) / n
        thr = mean + self.drift_k * math.sqrt(var)
        bounds = [0]
        last = 0
        for i in range(1, n):
            if i - last >= self.min_units and drift[i] > thr:
                bounds.append(i)
                last = i
        bounds.append(n)
        chunks: List[Chunk] = []
        for ci, (a, b) in enumerate(zip(bounds, bounds[1:])):
            while b - a > self.max_units:
                chunks.append(self._mk(tokens, ctx, ci, a, a + self.max_units))
                a += self.max_units
                ci += 1
            if b > a:
                chunks.append(self._mk(tokens, ctx, len(chunks), a, b))
        return chunks

    @staticmethod
    def _mk(tokens: Sequence[Token], ctx: Sequence[Vector], idx: int, a: int, b: int) -> Chunk:
        surface = " ".join(t.text for t in tokens[a:b])
        return Chunk(
            index=idx,
            token_ids=list(range(a, b)),
            char_start=tokens[a].start,
            char_end=tokens[b - 1].end,
            surface=surface,
            embedding=l2_normalize(mean_vec([ctx[i] for i in range(a, b)], len(ctx[a]))),
        )


# --------------------------------------------------------------------------- #
# Trainable heads
# --------------------------------------------------------------------------- #
ACT_FEATURE_DIM = 12
POLARITY_FEATURE_DIM = ACT_FEATURE_DIM
MODALS: tuple = ("ASSERTED", "HYPOTHETICAL", "CONDITIONAL")


def _softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def structural_features(
    tokens: Sequence[Token],
    ctx: Sequence[Vector],
    sent_spans: Sequence[Tuple[int, int]],
    sim_to_prev: float,
    has_code: bool,
) -> List[float]:
    """Language-agnostic, purely structural/typographic feature block."""
    n_tok = len(tokens) or 1
    n_sent = len(sent_spans) or 1
    drift: List[float] = []
    for i in range(1, len(ctx)):
        drift.append(1.0 - cosine(ctx[i - 1], ctx[i]))
    mean_drift = sum(drift) / len(drift) if drift else 0.0
    max_drift = max(drift) if drift else 0.0

    counts = {"none": 0.0, "period": 0.0, "question": 0.0, "exclaim": 0.0, "other": 0.0}
    for a, b in sent_spans:
        end = None
        for t in reversed(tokens[a:b]):
            if t.kind == "punct":
                end = t.text
                break
        if end is None:
            counts["none"] += 1.0
        elif end in (".", "\u3002"):
            counts["period"] += 1.0
        elif end in ("?", "\uff1f", "\u061f", "\u2047", "\u2049"):
            counts["question"] += 1.0
        elif end in ("!", "\uff01", "\u2048"):
            counts["exclaim"] += 1.0
        else:
            counts["other"] += 1.0
    tot = sum(counts.values()) or 1.0
    frac = [counts[k] / tot for k in ("none", "period", "question", "exclaim", "other")]

    return [
        min(1.0, n_sent / 8.0),
        min(1.0, n_tok / 120.0),
        mean_drift,
        max_drift,
        frac[0],
        frac[1],
        frac[2],
        frac[3],
        frac[4],
        max(0.0, min(1.0, sim_to_prev)),
        1.0 if has_code else 0.0,
        1.0,  # bias
    ]


class CognitiveActHead:
    """Speech-act / polarity / modality head.

    Three execution paths, resolved in order: ONNX -> PyTorch -> linear lite
    fallback. The fallback is still a *learned* linear model -- its weights are
    produced by ``scripts/train_heads.py`` and stored in ``models/``; only the
    bootstrap initialisation encodes structural (typographic) priors, never
    lexical word lists.
    """

    def __init__(self, dim: int, weights: Optional[Dict[str, Any]] = None) -> None:
        self.dim = int(dim)
        self.feat_dim = ACT_FEATURE_DIM
        self.in_dim = self.dim + self.feat_dim
        self.act_names = list(ACTS)
        self.backend = "linear-lite"
        self._torch_model = None
        w = weights or self._bootstrap()
        self._load_weights(w)

    # -- bootstrap (structural priors only) -------------------------------- #
    def _bootstrap(self) -> Dict[str, Any]:
        A, F, D = len(self.act_names), self.feat_dim, self.dim
        W = [[0.0] * (D + F) for _ in range(A)]
        b = [0.0] * A
        i_assert = self.act_names.index("ASSERT")
        i_q = self.act_names.index("QUESTION")
        i_confirm = self.act_names.index("CONFIRM")
        base = D
        for j in range(A):
            b[j] = -0.2
        b[i_assert] = 1.4
        W[i_q][base + 6] = 4.0      # question punctuation
        W[i_q][base + 8] = 0.6      # other terminal punctuation (CJK ?)
        W[i_assert][base + 4] = 1.0  # no terminal punctuation (inline)
        W[i_assert][base + 5] = 0.4  # period
        W[i_confirm][base + 9] = 1.2  # moderate similarity to previous turn
        pol_w = [0.0] * (D + F)
        return {
            "dim": D,
            "act_names": self.act_names,
            "act_W": W,
            "act_b": b,
            "pol_w": pol_w,
            "pol_b": 2.0,
            "modal_W": [[0.0] * (D + F) for _ in range(len(MODALS))],
            "modal_b": [1.2, -0.6, -0.6],
        }

    def _load_weights(self, w: Dict[str, Any]) -> None:
        if int(w.get("dim", -1)) != self.dim:
            w = self._bootstrap()
        self.act_W = w["act_W"]
        self.act_b = w["act_b"]
        self.pol_w = w.get("pol_w", [0.0] * self.in_dim)
        self.pol_b = float(w.get("pol_b", 2.0))
        self.modal_W = w.get("modal_W", [[0.0] * self.in_dim for _ in MODALS])
        self.modal_b = w.get("modal_b", [1.2, -0.6, -0.6])
        self.act_names = w.get("act_names", self.act_names)

    @classmethod
    def load(cls, settings: Settings, dim: int) -> "CognitiveActHead":
        head = cls(dim)
        # 1) ONNX (if onnxruntime present and file exists)
        onnx_path = settings.head_file(settings.cognitive_act_head_onnx)
        torch_path = settings.head_file(settings.cognitive_act_head_torch)
        lite_path = settings.head_file(settings.cognitive_act_head_lite)
        try:
            if Path(onnx_path).exists():
                if head._try_load_onnx(onnx_path):
                    return head
        except Exception:
            pass
        try:
            if Path(torch_path).exists():
                if head._try_load_torch(torch_path):
                    return head
        except Exception:
            pass
        try:
            if Path(lite_path).exists():
                data = json.loads(Path(lite_path).read_text(encoding="utf-8"))
                head._load_weights(data)
                head.backend = "linear-lite(trained)"
        except Exception:
            pass
        return head

    def _try_load_onnx(self, path: str) -> bool:  # pragma: no cover - optional
        import onnxruntime as ort  # type: ignore

        self._onnx = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.backend = "onnx"
        return True

    def _try_load_torch(self, path: str) -> bool:  # pragma: no cover - optional
        import torch  # type: ignore

        from .schemas import ACTS as _ACTS

        blob = torch.load(path, map_location="cpu")
        if int(blob.get("dim", -1)) != self.dim:
            return False
        model = _TorchActHead(self.dim, self.feat_dim, len(blob.get("act_names", _ACTS)))
        model.load_state_dict(blob["state_dict"])
        model.eval()
        self._torch_model = model
        self.act_names = list(blob.get("act_names", _ACTS))
        self.backend = "torch"
        return True

    # -- inference --------------------------------------------------------- #
    def classify(self, utt_emb: Vector, feats: Sequence[float]) -> Dict[str, Any]:
        x = list(utt_emb[: self.dim]) + list(feats[: self.feat_dim])
        x += [0.0] * (self.in_dim - len(x)) if len(x) < self.in_dim else []
        if self.backend == "torch" and self._torch_model is not None:  # pragma: no cover
            import torch

            with torch.no_grad():
                t = torch.tensor([x], dtype=torch.float32)
                act_logits, pol, modal_logits = self._torch_model(t)
                act_probs = _softmax([float(v) for v in act_logits[0]])
                polarity = float(pol[0])
                modal_probs = _softmax([float(v) for v in modal_logits[0]])
        else:
            act_logits = [sum(w * xi for w, xi in zip(row, x)) + self.act_b[i] for i, row in enumerate(self.act_W)]
            act_probs = _softmax(act_logits)
            polarity = math.tanh(sum(w * xi for w, xi in zip(self.pol_w, x)) + self.pol_b)
            modal_logits = [
                sum(w * xi for w, xi in zip(row, x)) + self.modal_b[i] for i, row in enumerate(self.modal_W)
            ]
            modal_probs = _softmax(modal_logits)
        top = max(range(len(act_probs)), key=lambda i: act_probs[i])
        mi = max(range(len(modal_probs)), key=lambda i: modal_probs[i])
        return {
            "act": self.act_names[top],
            "act_probs": {self.act_names[i]: round(act_probs[i], 6) for i in range(len(act_probs))},
            "act_confidence": round(act_probs[top], 6),
            "polarity": round(polarity, 6),
            "modal": MODALS[mi] if mi < len(MODALS) else "ASSERTED",
            "modal_confidence": round(modal_probs[mi], 6),
        }


class _TorchActHead:  # pragma: no cover - requires torch
    """Thin factory so ``torch.nn`` is only imported when torch exists."""

    def __new__(cls, dim: int, feat_dim: int, n_acts: int):  # type: ignore[misc]
        import torch.nn as nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(dim + feat_dim, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.GELU()
                )
                self.act = nn.Linear(128, n_acts)
                self.pol = nn.Linear(128, 1)
                self.modal = nn.Linear(128, 3)

            def forward(self, x):  # type: ignore[no-untyped-def]
                h = self.trunk(x)
                import torch

                return self.act(h), torch.tanh(self.pol(h)).squeeze(-1), self.modal(h)

        return _Net()


class EntityMergeScorer:
    """Trainable entity-resolution scorer (cosine + surface + type features)."""

    FEAT_DIM = 6

    def __init__(self, weights: Optional[Dict[str, Any]] = None) -> None:
        w = weights or self._bootstrap()
        self.w = [float(x) for x in w["w"]]
        self.b = float(w["b"])
        self.backend = "linear-lite"
        self._torch_model = None

    @staticmethod
    def _bootstrap() -> Dict[str, Any]:
        # Positive prior on embedding cosine + exact-surface equality.
        return {"w": [2.6, 2.4, 1.0, 0.4, 0.2, 0.2], "b": -1.7}

    @classmethod
    def load(cls, settings: Settings) -> "EntityMergeScorer":
        s = cls()
        lite = settings.head_file(settings.entity_merge_head_lite)
        try:
            if Path(lite).exists():
                data = json.loads(Path(lite).read_text(encoding="utf-8"))
                s.w = [float(x) for x in data["w"]]
                s.b = float(data["b"])
                s.backend = "linear-lite(trained)"
        except Exception:
            pass
        return s

    @staticmethod
    def features(cos: float, exact: bool, ngram_jac: float, same_type: bool,
                 len_ratio: float, script_match: bool) -> List[float]:
        return [
            max(0.0, cos),
            1.0 if exact else 0.0,
            ngram_jac,
            1.0 if same_type else 0.0,
            len_ratio,
            1.0 if script_match else 0.0,
        ]

    def score(self, feats: Sequence[float]) -> float:
        z = sum(w * f for w, f in zip(self.w, feats)) + self.b
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


# --------------------------------------------------------------------------- #
# AST code parser
# --------------------------------------------------------------------------- #
@dataclass
class CodeStructure:
    entities: List[EntitySpan] = field(default_factory=list)
    relations: List[Dict[str, Any]] = field(default_factory=list)
    ok: bool = False
    error: str = ""


class ASTCodeParser:
    """Extract entities/relations from embedded Python source via ``ast``."""

    def __init__(self) -> None:
        self.name = "ast-python"

    @staticmethod
    def extract_code_blocks(text: str) -> List[Tuple[int, str]]:
        """Return ``(offset, code)`` for fenced blocks.

        Fence detection uses the back-tick / tilde fence convention, which is a
        markup convention rather than a natural-language heuristic.
        """
        blocks: List[Tuple[int, str]] = []
        lines = text.splitlines(keepends=True)
        pos = 0
        i = 0
        while i < len(lines):
            stripped = lines[i].lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fence = stripped[:3]
                start_pos = pos + len(lines[i])
                j = i + 1
                buf: List[str] = []
                p = start_pos
                while j < len(lines):
                    if lines[j].lstrip().startswith(fence):
                        break
                    buf.append(lines[j])
                    p += len(lines[j])
                    j += 1
                blocks.append((start_pos, "".join(buf)))
                for k in range(i, min(j + 1, len(lines))):
                    pos += len(lines[k])
                i = j + 1
                continue
            pos += len(lines[i])
            i += 1
        return blocks

    def parse(self, code: str, base_offset: int = 0) -> CodeStructure:
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return CodeStructure(ok=False, error=str(exc))
        ents: List[EntitySpan] = []
        rels: List[Dict[str, Any]] = []
        seen: set = set()

        def add(name: str, kind: str) -> None:
            if not name:
                return
            key = (kind, name)
            if key in seen:
                return
            seen.add(key)
            ents.append(
                EntitySpan(
                    surface=name,
                    char_start=base_offset,
                    char_end=base_offset + len(name),
                    entity_type=f"code_{kind}",
                    salience=0.8,
                    confidence=0.9,
                )
            )

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                add(node.name, "symbol")
                rels.append({"kind": "defines", "target": node.name, "line": getattr(node, "lineno", 0)})
            elif isinstance(node, ast.Import):
                for a in node.names:
                    add(a.name.split(".")[-1], "module")
                    rels.append({"kind": "imports", "target": a.name, "line": getattr(node, "lineno", 0)})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                add(mod.split(".")[-1] if mod else "", "module")
                for a in node.names:
                    add(a.name, "symbol")
                    rels.append({"kind": "imports", "target": f"{mod}.{a.name}", "line": getattr(node, "lineno", 0)})
            elif isinstance(node, ast.Call):
                fn = node.func
                name = getattr(fn, "id", None) or getattr(fn, "attr", None)
                if name:
                    rels.append({"kind": "calls", "target": name, "line": getattr(node, "lineno", 0)})
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        add(t.id, "variable")
                        rels.append({"kind": "assigns", "target": t.id, "line": getattr(node, "lineno", 0)})
        return CodeStructure(entities=ents, relations=rels, ok=True)


# --------------------------------------------------------------------------- #
# Perception pipeline
# --------------------------------------------------------------------------- #
@dataclass
class RawProposition:
    subject_idx: int
    object_idx: Optional[int]
    object_literal: Optional[str]
    predicate_surface: str
    predicate_embedding: Vector
    polarity: float
    act: str
    modal: str
    confidence: float
    embedding: Vector
    char_start: int
    char_end: int
    sentence: str
    # Explicit subject/object *surfaces*. Empty means "resolve the entity from
    # ``subject_idx`` / ``object_idx``" (the cold-start path). When a warm corpus
    # lets the extraction pivot on learned function words these carry the
    # repaired NP heads directly ("the deployment region" -> "deployment region").
    subject_surface: str = ""
    object_surface: str = ""


@dataclass
class PerceptionResult:
    text: str
    speaker: str
    turn_id: str
    tokens: List[Token]
    chunks: List[Chunk]
    entities: List[EntitySpan]
    raw_propositions: List[RawProposition]
    act: Dict[str, Any]
    embedding: Vector
    code: Optional[CodeStructure]
    notes: List[str] = field(default_factory=list)
    struct_features: List[float] = field(default_factory=list)


class PerceptionPipeline:
    """Turn -> structured perception (entities, propositions, act, code)."""

    def __init__(self, settings: Settings, backend: Optional[EmbeddingBackend] = None,
                 act_head: Optional[CognitiveActHead] = None) -> None:
        self.settings = settings
        self.backend = backend or get_embedding_backend(settings)
        self.chunker = LateChunker(settings)
        self.act_head = act_head or CognitiveActHead.load(settings, self.backend.dim)
        self.code_parser = ASTCodeParser()
        self._prev_utt: Vector = []
        self._prev_text: str = ""

    # ---------------------------------------------------------------- #
    def analyze(self, text: str) -> Tuple[List[Token], List[Vector], List[Tuple[int, int]], Vector, List[float]]:
        """Embedding + structural analysis with no session-state mutation.

        Used by online feedback / head training where the utterance must not
        disturb the running ``_prev_utt`` context.
        """
        dim = self.backend.dim
        tokens = tokenize(text)
        content = [t for t in tokens if t.kind in ("word", "char")]
        if not content:
            return tokens, [[0.0] * dim], [], [0.0] * dim, [0.0] * ACT_FEATURE_DIM
        embs = self.backend.encode([t.norm for t in content])
        ctx = self.chunker.contextualize(embs)
        cti = {id(t): i for i, t in enumerate(content)}
        full_ctx = [ctx[cti[id(t)]] if id(t) in cti else [0.0] * dim for t in tokens]
        sent = split_sentences(tokens)
        utt = l2_normalize(mean_vec(ctx, dim))
        feats = structural_features(tokens, full_ctx, sent, 0.0, False)
        return tokens, full_ctx, sent, utt, feats

    # ---------------------------------------------------------------- #
    def ingest(
        self,
        text: str,
        *,
        speaker: str = "",
        turn_id: str = "",
        df_lookup: Optional[Callable[[str], int]] = None,
        doc_count: int = 0,
        structured_hints: Optional[Dict[str, Any]] = None,
    ) -> PerceptionResult:
        hints = structured_hints or {}
        tokens = tokenize(text)
        notes: List[str] = []

        content_tokens = [t for t in tokens if t.kind in ("word", "char")]
        if not content_tokens:
            act = {"act": "META", "polarity": 1.0, "modal": "ASSERTED", "act_confidence": 1.0,
                   "act_probs": {}, "modal_confidence": 1.0}
            return PerceptionResult(text, speaker, turn_id, tokens, [], [], [], act, [], None,
                                    notes=["empty-content turn"])

        token_embs = self.backend.encode([t.norm for t in content_tokens])
        ctx = self.chunker.contextualize(token_embs)
        # map back to the full token index space
        full_ctx: List[Vector] = []
        cti = {id(t): i for i, t in enumerate(content_tokens)}
        for t in tokens:
            full_ctx.append(ctx[cti[id(t)]] if id(t) in cti else [0.0] * self.backend.dim)

        chunks = self.chunker.segment(tokens, full_ctx)
        sent_spans = split_sentences(tokens)

        utt_emb = l2_normalize(mean_vec([ctx[i] for i in range(len(content_tokens))], self.backend.dim))
        sim_prev = cosine(utt_emb, self._prev_utt) if self._prev_utt else 0.0

        code = None
        code_blocks = self.code_parser.extract_code_blocks(text)
        if code_blocks:
            merged = CodeStructure()
            for off, block in code_blocks:
                st = self.code_parser.parse(block, off)
                if st.ok:
                    merged.ok = True
                    merged.entities.extend(st.entities)
                    merged.relations.extend(st.relations)
                else:
                    merged.error = st.error
            code = merged if (merged.ok or merged.entities) else None

        has_code = code is not None
        feats = structural_features(tokens, full_ctx, sent_spans, sim_prev, has_code)
        act = self.act_head.classify(utt_emb, feats)
        if hints.get("act"):
            act["act"] = str(hints["act"])
            act["act_confidence"] = max(float(act.get("act_confidence", 0.5)), 0.95)
        if "polarity" in hints:
            act["polarity"] = float(hints["polarity"])
        if hints.get("modal"):
            act["modal"] = str(hints["modal"])

        entities = self._extract_entities(text, tokens, full_ctx, sent_spans, df_lookup, doc_count)
        if code:
            entities.extend(code.entities)
            notes.append(f"ast:{len(code.relations)} code relations")

        raw = self._extract_propositions(text, tokens, full_ctx, sent_spans, entities, act,
                                         df_lookup, doc_count)

        self._prev_utt = utt_emb
        self._prev_text = text
        return PerceptionResult(
            text, speaker, turn_id, tokens, chunks, entities, raw, act, utt_emb, code, notes,
            struct_features=feats,
        )

    # ---------------------------------------------------------------- #
    def _extract_entities(
        self,
        text: str,
        tokens: Sequence[Token],
        ctx: Sequence[Vector],
        sent_spans: Sequence[Tuple[int, int]],
        df_lookup: Optional[Callable[[str], int]],
        doc_count: int,
    ) -> List[EntitySpan]:
        st = self.settings
        df_lookup = df_lookup or (lambda _t: 0)
        N = max(0, doc_count)
        cold = N < 2
        max_units = st.entity_span_max_units

        candidates: List[Tuple[float, int, int, float]] = []  # (score, a, b, conf)
        for a_s, b_s in sent_spans:
            idxs = [i for i in range(a_s, b_s) if tokens[i].kind in ("word", "char")]
            if not idxs:
                continue
            L = len(idxs)
            local: List[Tuple[float, int, int, float]] = []
            for n in range(1, min(max_units, L) + 1):
                for start in range(0, L - n + 1):
                    anchored = start == 0 or start + n == L
                    # Cold start (no IDF signal yet): clauses anchor their
                    # subject/object at the boundaries, so restrict candidates
                    # to boundary spans -- still a purely structural rule.
                    if cold and not anchored:
                        continue
                    grp = idxs[start : start + n]
                    words = [normalize_text(tokens[i].text) for i in grp]
                    idf_terms = [math.log((N + 1.0 + st.idf_smoothing) / (df_lookup(w) + st.idf_smoothing)) + 1.0
                                 for w in words]
                    idf = sum(idf_terms) / len(idf_terms)
                    embs = [ctx[i] for i in grp]
                    if n > 1:
                        pair = [cosine(embs[i], embs[j]) for i in range(n) for j in range(i + 1, n)]
                        cohesion = (sum(pair) / len(pair) + 1.0) / 2.0
                    else:
                        cohesion = 0.62
                    length_prior = 1.15 if n == 1 else (1.0 if n == 2 else (0.8 if n == 3 else 0.66))
                    score = (0.5 * idf + 0.3 * cohesion + 0.2 * (1.0 if anchored else 0.0)) * length_prior
                    local.append((score, grp[0], grp[-1], score))
            candidates.extend(local)

        if not candidates:
            return []

        best = max(c[0] for c in candidates)
        thr = max(st.entity_salience_floor, 0.72 * best)
        candidates = [c for c in candidates if c[0] >= thr]
        candidates.sort(key=lambda c: (-c[0], c[1] - c[2]))

        chosen: List[Tuple[int, int, float]] = []
        used: set = set()
        for sc, i0, i1, _cf in candidates:
            if any(i in used for i in range(i0, i1 + 1)):
                continue
            chosen.append((i0, i1, sc))
            used.update(range(i0, i1 + 1))
            if len(chosen) >= st.max_entities_per_turn:
                break
        chosen.sort(key=lambda c: c[0])

        out: List[EntitySpan] = []
        top = max((c[2] for c in chosen), default=1.0) or 1.0
        for i0, i1, sc in chosen:
            surface = " ".join(tokens[i].text for i in range(i0, i1 + 1))
            span_emb = l2_normalize(mean_vec([ctx[i] for i in range(i0, i1 + 1)], len(ctx[i0])))
            chars = [ch for ch in surface if ch.isalnum()]
            etype = "quantity" if chars and all(ch.isdigit() for ch in chars) else "term"
            out.append(
                EntitySpan(
                    surface=surface,
                    char_start=tokens[i0].start,
                    char_end=tokens[i1].end,
                    entity_type=etype,
                    salience=round(sc / top, 6),
                    confidence=round(min(0.95, 0.4 + 0.5 * (sc / top)), 6),
                    embedding=span_emb,
                )
            )
        return out

    # ---------------------------------------------------------------- #
    def _learned_fw(self, tok: Token, df_lookup: Callable[[str], int], N: int) -> bool:
        """Learned function-word test (df statistic only -- never a word list).

        A token is *function-like* once the corpus is large enough
        (``doc_count >= hygiene_min_docs``) and the token recurs in at least
        ``fw_min_df`` documents with a ``df / doc_count`` ratio at or above
        ``hygiene_function_word_df_ratio``. The absolute floor stops a tiny,
        repetitive corpus from mislabelling a recurring *content* word.
        """
        st = self.settings
        if N < st.hygiene_min_docs:
            return False
        w = normalize_text(tok.text)
        try:
            df = int(df_lookup(w))
        except Exception:  # pragma: no cover - defensive
            df = 0
        if df < 3:
            return False
        return (df / float(max(1, N))) >= st.hygiene_function_word_df_ratio

    def _warm_span_split(
        self,
        idxs: Sequence[int],
        tokens: Sequence[Token],
        df_lookup: Callable[[str], int],
        N: int,
    ) -> Optional[Tuple[List[int], List[int], List[int]]]:
        """Split a sentence at its *last* internal learned-function-word run.

        This is the purely structural "pivot" a copula / preposition provides:
        everything before is the subject NP, the run itself is the relation, and
        everything after is the object NP. Function words left on the NP edges
        are peeled off. Returns ``None`` when the sentence has no such pivot, so
        the caller falls back to the entity-span path.
        """
        toks = [tokens[i] for i in idxs]
        n = len(toks)
        fw = [self._learned_fw(t, df_lookup, N) for t in toks]
        best: Optional[Tuple[int, int]] = None
        i = 0
        while i < n:
            if fw[i]:
                j = i
                while j < n and fw[j]:
                    j += 1
                before = any(not fw[k] for k in range(0, i))
                after = any(not fw[k] for k in range(j, n))
                if before and after:
                    best = (i, j)  # keep the LAST internal pivot
                i = j
            else:
                i += 1
        if best is None:
            return None
        i, j = best
        subj = list(idxs[:i])
        pred = list(idxs[i:j])
        obj = list(idxs[j:])
        while subj and self._learned_fw(tokens[subj[0]], df_lookup, N):
            subj.pop(0)
        while subj and self._learned_fw(tokens[subj[-1]], df_lookup, N):
            subj.pop()
        while obj and self._learned_fw(tokens[obj[0]], df_lookup, N):
            obj.pop(0)
        while obj and self._learned_fw(tokens[obj[-1]], df_lookup, N):
            obj.pop()
        if not subj or not obj:
            return None
        return subj, pred, obj

    # ---------------------------------------------------------------- #
    def _extract_propositions(
        self,
        text: str,
        tokens: Sequence[Token],
        ctx: Sequence[Vector],
        sent_spans: Sequence[Tuple[int, int]],
        entities: Sequence[EntitySpan],
        act: Dict[str, Any],
        df_lookup: Optional[Callable[[str], int]] = None,
        doc_count: int = 0,
    ) -> List[RawProposition]:
        df_lookup = df_lookup or (lambda _t: 0)
        N = max(0, doc_count)
        # index entity spans by their token range
        ent_ranges: List[Tuple[int, int, int]] = []
        for ei, e in enumerate(entities):
            a = b = None
            for i, t in enumerate(tokens):
                if t.start >= e.char_start and a is None:
                    a = i
                if t.end <= e.char_end:
                    b = i
            if a is not None and b is not None:
                ent_ranges.append((a, b, ei))

        props: List[RawProposition] = []
        for a_s, b_s in sent_spans:
            sentence = text[tokens[a_s].start : tokens[b_s - 1].end]
            idxs = [i for i in range(a_s, b_s) if tokens[i].kind in ("word", "char")]
            if not idxs:
                continue

            # ---- warm path: pivot on *learned* function words -------------- #
            # Once the corpus can identify function words, subject/predicate/
            # object are split at the relation pivot. This is what stops
            # predicate bleed ("Our | infrastructure budget is 8 million |
            # dollars") and keeps subject keys stable across turns.
            warm = self._warm_span_split(idxs, tokens, df_lookup, N)
            if warm is not None:
                subj_i, pred_i, obj_i = warm
                subj_surface = " ".join(tokens[i].text for i in subj_i)
                pred_surface = " ".join(tokens[i].text for i in pred_i)
                obj_surface = " ".join(tokens[i].text for i in obj_i)
                emb = self._span_embedding([tokens[i] for i in pred_i], ctx, pred_i)
                props.append(
                    RawProposition(
                        subject_idx=-1,
                        object_idx=None,
                        object_literal=None,
                        predicate_surface=pred_surface,
                        predicate_embedding=emb,
                        polarity=float(act.get("polarity", 1.0)),
                        act=str(act.get("act", "ASSERT")),
                        modal=str(act.get("modal", "ASSERTED")),
                        confidence=round(float(act.get("act_confidence", 0.5)) * 0.8 + 0.15, 6),
                        embedding=l2_normalize(
                            [0.6 * a + 0.4 * b for a, b in zip(ctx[subj_i[0]], ctx[obj_i[0]])]
                        ),
                        char_start=tokens[a_s].start,
                        char_end=tokens[b_s - 1].end,
                        sentence=sentence,
                        subject_surface=subj_surface,
                        object_surface=obj_surface,
                    )
                )
                continue

            # ---- cold / fallback path: boundary entity spans --------------- #
            if not ent_ranges:
                continue
            in_sent = [r for r in ent_ranges if r[0] >= a_s and r[1] < b_s]
            if not in_sent:
                continue
            in_sent.sort(key=lambda r: r[0])
            covered: set = set()
            for r in in_sent:
                covered.update(range(r[0], r[1] + 1))

            if len(in_sent) >= 2:
                subj = in_sent[0]
                obj = in_sent[-1]
                mid = [i for i in range(subj[1] + 1, obj[0]) if i not in covered]
                pred_tokens = [tokens[i] for i in mid if tokens[i].kind in ("word", "char")]
                if not pred_tokens:
                    # The whole gap between subject and object is itself covered
                    # by an intermediate entity span (e.g. "alpha [team server
                    # cost] 500"). Falling back to an empty predicate would make
                    # every such relation collide onto one predicate id, so use
                    # the *entire* intervening token span instead -- a purely
                    # structural rule that needs no word list.
                    mid = [i for i in range(subj[1] + 1, obj[0])
                           if tokens[i].kind in ("word", "char")]
                    pred_tokens = [tokens[i] for i in mid]
                if pred_tokens:
                    p_start, p_end = mid[0], mid[-1]
                    pred_surface = " ".join(t.text for t in pred_tokens)
                else:
                    p_start = subj[1]
                    p_end = subj[1]
                    pred_surface = ""
                emb = self._span_embedding(pred_tokens, ctx, mid)
                props.append(
                    RawProposition(
                        subject_idx=subj[2],
                        object_idx=obj[2],
                        object_literal=None,
                        predicate_surface=pred_surface,
                        predicate_embedding=emb,
                        polarity=float(act.get("polarity", 1.0)),
                        act=str(act.get("act", "ASSERT")),
                        modal=str(act.get("modal", "ASSERTED")),
                        confidence=round(float(act.get("act_confidence", 0.5)) * 0.8 + 0.15, 6),
                        embedding=l2_normalize(
                            [0.6 * a + 0.4 * b for a, b in zip(ctx[subj[0]], ctx[obj[0]])]
                        ),
                        char_start=tokens[a_s].start,
                        char_end=tokens[b_s - 1].end,
                        sentence=sentence,
                    )
                )
            else:
                subj = in_sent[0]
                rest = [i for i in range(a_s, b_s) if i not in covered and tokens[i].kind in ("word", "char")]
                pred_surface = " ".join(tokens[i].text for i in rest)
                emb = self._span_embedding([tokens[i] for i in rest], ctx, rest)
                props.append(
                    RawProposition(
                        subject_idx=subj[2],
                        object_idx=None,
                        object_literal=None,
                        predicate_surface=pred_surface,
                        predicate_embedding=emb,
                        polarity=float(act.get("polarity", 1.0)),
                        act=str(act.get("act", "ASSERT")),
                        modal=str(act.get("modal", "ASSERTED")),
                        confidence=round(float(act.get("act_confidence", 0.5)) * 0.7 + 0.15, 6),
                        embedding=l2_normalize(list(ctx[subj[0]])),
                        char_start=tokens[a_s].start,
                        char_end=tokens[b_s - 1].end,
                        sentence=sentence,
                    )
                )
        return self._dedupe(props)

    def _span_embedding(self, pred_tokens: Sequence[Token], ctx: Sequence[Vector], idxs: Sequence[int]) -> Vector:
        if idxs:
            return l2_normalize(mean_vec([ctx[i] for i in idxs], len(ctx[idxs[0]])))
        # empty predicate -> a stable "co-occurrence" direction derived from the
        # utterance-independent zero vector (caller re-normalises on merge).
        return [0.0] * self.backend.dim

    @staticmethod
    def _dedupe(props: List[RawProposition]) -> List[RawProposition]:
        seen: set = set()
        out: List[RawProposition] = []
        for p in props:
            key = (p.subject_idx, p.object_idx, p.predicate_surface, round(p.polarity, 3),
                   getattr(p, "subject_surface", ""), getattr(p, "object_surface", ""))
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
        return out


__all__ = [
    "Token",
    "tokenize",
    "normalize_text",
    "script_of",
    "split_sentences",
    "TERMINAL_PUNCT",
    "cosine",
    "l2_normalize",
    "mean_vec",
    "vec_to_bytes",
    "bytes_to_vec",
    "char_ngrams",
    "jaccard",
    "EmbeddingBackend",
    "HashedNgramBackend",
    "OnnxEncoderBackend",
    "TorchEncoderBackend",
    "get_embedding_backend",
    "Chunk",
    "LateChunker",
    "CognitiveActHead",
    "EntityMergeScorer",
    "ACT_FEATURE_DIM",
    "MODALS",
    "structural_features",
    "ASTCodeParser",
    "CodeStructure",
    "RawProposition",
    "PerceptionResult",
    "PerceptionPipeline",
    "estimate_token_count",
]
