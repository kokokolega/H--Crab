"""Offline trainer for the Neural H-CRAB heads.

This script trains the two *learnable* components of the engine **without any
external LLM API call and without any language-specific word list**:

1. ``CognitiveActHead`` -- speech-act / polarity / modality classifier. Two
   interchangeable trainers are provided and selected automatically:

   * ``--backend torch`` (or ``auto``): an actual ``torch.nn`` MLP
     (``perception._TorchActHead``) trained with Adam, saved as ``.pt``.
   * ``--backend lite`` (fallback when torch is unavailable): the dependency-free
     linear head (``w . x + b``) trained with mini-batch SGD + momentum, saved as
     ``cognitive_act_head.json``. This is the exact same parameterisation the
     engine executes on a bare CPU.

2. ``EntityMergeScorer`` -- a logistic entity-resolution scorer over 6 features
   (cosine, exact-surface, char-ngram Jaccard, type match, length ratio, script
   match), trained with logistic SGD and saved as ``entity_merge_head.json``.

The **training signal is structural** (terminal punctuation, similarity to the
previous utterance, typographic shape) plus multilingual *data*; the engine
itself never hardcodes a stop-word / pronoun / honorific / capitalization rule.

Usage
-----
::

    python neural_hcrab/scripts/train_heads.py                     # auto backend
    python neural_hcrab/scripts/train_heads.py --epochs 40 --lr 0.05
    python neural_hcrab/scripts/train_heads.py --data my_acts.jsonl
    python neural_hcrab/scripts/train_heads.py --backend lite

``--data`` expects JSON-lines, each object::

    {"text": "...", "act": "QUESTION", "polarity": -1.0, "modal": "ASSERTED",
     "prev": "optional previous turn text"}
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# --- make the package importable when run as a plain script ----------------- #
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from neural_hcrab.config.settings import Settings, get_settings  # noqa: E402
from neural_hcrab.hcrab_core.perception import (  # noqa: E402
    ACT_FEATURE_DIM,
    MODALS,
    CognitiveActHead,
    EntityMergeScorer,
    PerceptionPipeline,
    char_ngrams,
    cosine,
    get_embedding_backend,
    jaccard,
    normalize_text,
    script_of,
    structural_features,
)
from neural_hcrab.hcrab_core.schemas import ACTS  # noqa: E402


# --------------------------------------------------------------------------- #
# Synthetic, multilingual, *structural* training data
# --------------------------------------------------------------------------- #
# The strings below are DATA (author-supplied utterances across several scripts),
# not heuristics: the engine never consults them at inference time.
_DECL = {
    "en": "The meeting is on Tuesday.",
    "hi": "बैठक मंगलवार को है।",
    "ta": "கூட்டம் செவ்வாய்க்கிழமை உள்ளது.",
    "he": "הפגישה תתקיים ביום שלישי.",
    "ru": "Встреча состоится во вторник.",
    "zh": "会议在星期二。",
    "ar": "الاجتماع يوم الثلاثاء.",
    "es": "La reunión es el martes.",
}
_QUESTION = {
    "en": "Where is the meeting?",
    "hi": "बैठक कहाँ है?",
    "ta": "கூட்டம் எங்கே?",
    "he": "איפה הפגישה?",
    "ru": "Где встреча?",
    "zh": "会议在哪里？",
    "ar": "أين الاجتماع؟",
    "es": "¿Dónde es la reunión?",
}
_REQUEST = {
    "en": "Please send the report today.",
    "hi": "कृपया रिपोर्ट आज भेजें।",
    "ta": "தயவுசெய்து அறிக்கையை இன்று அனுப்புங்கள்.",
    "he": "בבקשה שלח את הדוח היום.",
    "ru": "Пожалуйста, отправьте отчёт сегодня.",
    "zh": "请今天发送报告。",
    "ar": "أرسل التقرير اليوم من فضلك.",
    "es": "Por favor envía el informe hoy.",
}
_DENY = {
    "en": "Alice does not live in Paris.",
    "hi": "अमित दिल्ली में नहीं रहता।",
    "ta": "ஆலிஸ் பாரிஸில் வாழவில்லை.",
    "he": "אליס לא גרה בפריז.",
    "ru": "Алиса не живёт в Париже.",
    "zh": "爱丽丝不住在巴黎。",
    "ar": "أليس لا تعيش في باريس.",
    "es": "Alice no vive en París.",
}
_HYPOTH = {
    "en": "Maybe the price could rise next year.",
    "hi": "शायद अगले साल कीमत बढ़ सकती है।",
    "ta": "ஒருவேளை அடுத்த ஆண்டு விலை உயரலாம்.",
    "he": "אולי המחיר יעלה בשנה הבאה.",
    "ru": "Возможно, цена вырастет в следующем году.",
    "zh": "也许明年价格会上涨。",
    "ar": "ربما يرتفع السعر العام القادم.",
    "es": "Quizás el precio suba el año que viene.",
}
_META = {
    "en": "Thanks, that helps!",
    "hi": "धन्यवाद, इससे मदद मिली!",
    "ta": "நன்றி, அது உதவியது!",
    "he": "תודה, זה עוזר!",
    "ru": "Спасибо, это помогает!",
    "zh": "谢谢，这有帮助！",
    "ar": "شكرًا، هذا مفيد!",
    "es": "¡Gracias, eso ayuda!",
}
_CORRECT = {
    "en": "Sorry, I meant Berlin, not Paris.",
    "hi": "माफ़ कीजिए, मेरा मतलब बर्लिन था, पेरिस नहीं।",
    "ta": "மன்னிக்கவும், நான் சொன்னது பெர்லின், பாரிஸ் அல்ல.",
    "he": "סליחה, התכוונתי לברלין, לא לפריז.",
    "ru": "Извините, я имел в виду Берлин, а не Париж.",
    "zh": "抱歉，我说的是柏林，不是巴黎。",
    "ar": "آسف، قصدت برلين وليس باريس.",
    "es": "Perdón, quise decir Berlín, no París.",
}


def _mk(text: str, act: str, *, prev: Optional[str] = None,
        polarity: float = 1.0, modal: str = "ASSERTED") -> Dict[str, Any]:
    return {"text": text, "act": act, "prev": prev, "polarity": polarity, "modal": modal}


def build_synthetic_act_dataset(seed: int = 7) -> List[Dict[str, Any]]:
    """Assemble a labelled, multilingual dataset from the templates above."""
    rows: List[Dict[str, Any]] = []
    for lang in _DECL:
        rows.append(_mk(_DECL[lang], "ASSERT"))
        rows.append(_mk(_QUESTION[lang], "QUESTION"))
        rows.append(_mk(_REQUEST[lang], "REQUEST"))
        rows.append(_mk(_DENY[lang], "DENY", polarity=-1.0))
        rows.append(_mk(_HYPOTH[lang], "HYPOTHESIZE", modal="HYPOTHETICAL"))
        rows.append(_mk(_META[lang], "META"))
        rows.append(_mk(_CORRECT[lang], "CORRECT"))
    rows.append(_mk("Alice lives in Paris.", "ASSERT"))
    rows.append(_mk("Bob works at Acme.", "ASSERT"))
    # NOTE: CONFIRM / RETRACT are intentionally *not* synthesised here. An echo
    # of the previous turn has the exact same text (hence identical structural
    # features and embedding) as an ASSERT, so the only separating signal would
    # be ``sim_to_prev``. With dense neural embeddings any two topically related
    # consecutive turns already score ~0.85, so keying on that feature makes the
    # head relabel ordinary follow-up assertions as RETRACT/CONFIRM. These acts
    # stay available at inference via structured hints / online feedback
    # (``retract_prop``, ``reinforce``) without corrupting plain assertions.
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows


def load_dataset(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("act") not in ACTS:
                continue
            rows.append(_mk(
                str(obj["text"]), str(obj["act"]),
                prev=obj.get("prev"),
                polarity=float(obj.get("polarity", 1.0)),
                modal=str(obj.get("modal", "ASSERTED")),
            ))
    return rows


# --------------------------------------------------------------------------- #
# Feature extraction (mirrors the engine's inference path exactly)
# --------------------------------------------------------------------------- #
class FeatureBuilder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend = get_embedding_backend(settings)
        self.pipeline = PerceptionPipeline(settings, backend=self.backend)
        self.dim = self.backend.dim

    def _encode(self, text: str) -> Tuple[Any, Any, Any, List[float]]:
        tokens, full_ctx, sent, utt, _feats = self.pipeline.analyze(text)
        return tokens, full_ctx, sent, utt

    def vector(self, text: str, prev: Optional[str]) -> List[float]:
        tokens, full_ctx, sent, utt = self._encode(text)
        sim = 0.0
        if prev:
            _t, _c, _s, p_utt = self._encode(prev)
            sim = cosine(utt, p_utt)
        feats = structural_features(tokens, full_ctx, sent, sim, False)
        x = list(utt[: self.dim]) + list(feats[:ACT_FEATURE_DIM])
        if len(x) < self.dim + ACT_FEATURE_DIM:
            x += [0.0] * (self.dim + ACT_FEATURE_DIM - len(x))
        return x


# --------------------------------------------------------------------------- #
# Pure-python linear trainer (dependency-free fallback)
# --------------------------------------------------------------------------- #
class LiteActTrainer:
    """SGD (+momentum) trainer for the linear ``CognitiveActHead``."""

    def __init__(self, head: CognitiveActHead, lr: float = 0.05,
                 momentum: float = 0.9, l2: float = 1e-4, seed: int = 0) -> None:
        self.head = head
        self.lr = lr
        self.momentum = momentum
        self.l2 = l2
        self.rng = random.Random(seed)
        self._v_actW = [[0.0] * len(r) for r in head.act_W]
        self._v_actb = [0.0] * len(head.act_b)
        self._v_polw = [0.0] * len(head.pol_w)
        self._v_modalW = [[0.0] * len(r) for r in head.modal_W]

    @staticmethod
    def _softmax(z: Sequence[float]) -> List[float]:
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e) or 1.0
        return [v / s for v in e]

    def _step(self, x: List[float], act_i: int, pol_t: float, modal_i: int) -> float:
        h = self.head
        # ---- act head ----
        logits = [sum(w * xi for w, xi in zip(row, x)) + h.act_b[i] for i, row in enumerate(h.act_W)]
        probs = self._softmax(logits)
        loss = -math.log(max(1e-9, probs[act_i]))
        for i, row in enumerate(h.act_W):
            g = probs[i] - (1.0 if i == act_i else 0.0)
            for j in range(len(x)):
                grad = g * x[j] + self.l2 * row[j]
                self._v_actW[i][j] = self.momentum * self._v_actW[i][j] - self.lr * grad
                row[j] += self._v_actW[i][j]
            gb = g + self.l2 * h.act_b[i]
            self._v_actb[i] = self.momentum * self._v_actb[i] - self.lr * gb
            h.act_b[i] += self._v_actb[i]
        # ---- polarity head (tanh + MSE) ----
        z = sum(w * xi for w, xi in zip(h.pol_w, x)) + h.pol_b
        pol = math.tanh(z)
        dpol = 2.0 * (pol - pol_t) * (1.0 - pol * pol)  # dMSE/dz
        for j in range(len(x)):
            grad = dpol * x[j] + self.l2 * h.pol_w[j]
            self._v_polw[j] = self.momentum * self._v_polw[j] - self.lr * grad
            h.pol_w[j] += self._v_polw[j]
        h.pol_b -= self.lr * dpol
        # ---- modal head ----
        mlogits = [sum(w * xi for w, xi in zip(row, x)) + h.modal_b[i] for i, row in enumerate(h.modal_W)]
        mprobs = self._softmax(mlogits)
        for i, row in enumerate(h.modal_W):
            g = mprobs[i] - (1.0 if i == modal_i else 0.0)
            for j in range(len(x)):
                grad = g * x[j] + self.l2 * row[j]
                self._v_modalW[i][j] = self.momentum * self._v_modalW[i][j] - self.lr * grad
                row[j] += self._v_modalW[i][j]
            h.modal_b[i] -= self.lr * g
        return loss

    def fit(self, xs: List[List[float]], acts: List[int], pols: List[float],
            modals: List[int], epochs: int = 30, batch_size: int = 16,
            verbose: bool = True) -> float:
        n = len(xs)
        order = list(range(n))
        last_loss = 0.0
        for ep in range(epochs):
            self.rng.shuffle(order)
            total = 0.0
            for start in range(0, n, batch_size):
                idxs = order[start : start + batch_size]
                for i in idxs:
                    total += self._step(xs[i], acts[i], pols[i], modals[i])
            last_loss = total / max(1, n)
            if verbose and (ep % max(1, epochs // 6) == 0 or ep == epochs - 1):
                acc = self.accuracy(xs, acts)
                print(f"  [lite] epoch {ep:3d}  loss={last_loss:.4f}  act_acc={acc:.3f}")
        return last_loss

    def accuracy(self, xs: List[List[float]], acts: List[int]) -> float:
        h = self.head
        correct = 0
        for x, y in zip(xs, acts):
            logits = [sum(w * xi for w, xi in zip(row, x)) + h.act_b[i] for i, row in enumerate(h.act_W)]
            if max(range(len(logits)), key=lambda i: logits[i]) == y:
                correct += 1
        return correct / max(1, len(xs))


# --------------------------------------------------------------------------- #
# Torch trainer (optional)
# --------------------------------------------------------------------------- #
def train_torch_head(settings: Settings, fb: FeatureBuilder, rows: Sequence[Dict[str, Any]],
                     epochs: int, lr: float, seed: int) -> Optional[Dict[str, Any]]:
    try:
        import torch  # noqa: F401
        from neural_hcrab.hcrab_core.perception import _TorchActHead
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"  [torch] unavailable ({exc}); skipping torch trainer")
        return None

    import torch

    torch.manual_seed(seed)
    act_names = list(ACTS)
    act_idx = {a: i for i, a in enumerate(act_names)}
    modal_idx = {m: i for i, m in enumerate(MODALS)}

    xs = [fb.vector(r["text"], r.get("prev")) for r in rows]
    ya = [act_idx.get(r["act"], act_idx["ASSERT"]) for r in rows]
    yp = [float(r.get("polarity", 1.0)) for r in rows]
    ym = [modal_idx.get(r.get("modal", "ASSERTED"), 0) for r in rows]

    X = torch.tensor(xs, dtype=torch.float32)
    Ya = torch.tensor(ya, dtype=torch.long)
    Yp = torch.tensor(yp, dtype=torch.float32)
    Ym = torch.tensor(ym, dtype=torch.long)

    model = _TorchActHead(fb.dim, ACT_FEATURE_DIM, len(act_names))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ce = torch.nn.CrossEntropyLoss()
    mse = torch.nn.MSELoss()

    n = len(rows)
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, 16):
            idx = perm[s : s + 16]
            opt.zero_grad()
            act_logits, pol, modal_logits = model(X[idx])
            loss = ce(act_logits, Ya[idx]) + mse(pol, Yp[idx]) + 0.5 * ce(modal_logits, Ym[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        if ep % max(1, epochs // 6) == 0 or ep == epochs - 1:
            with torch.no_grad():
                pred = model(X)[0].argmax(dim=-1)
                acc = float((pred == Ya).float().mean().item())
            print(f"  [torch] epoch {ep:3d}  loss={total / n:.4f}  act_acc={acc:.3f}")

    return {"state_dict": model.state_dict(), "dim": fb.dim, "act_names": act_names}


# --------------------------------------------------------------------------- #
# Entity-merge scorer training
# --------------------------------------------------------------------------- #
_ENT_BASES = [
    "Alice", "Bob", "Acme Corporation", "Berlin", "Paris",
    "अमित", "ஆலிஸ்", "אליס", "Алиса", "爱丽丝", "القاهرة",
    "Nile River", "2026", "ID-4471",
]


def build_entity_pairs(seed: int = 11) -> List[Tuple[str, str, int]]:
    """Generate (surface_a, surface_b, label) pairs from string perturbations.

    Positives are *identity-preserving surface variants* (case / width /
    whitespace / truncation artefacts) -- a typographic notion of sameness, not a
    lexical rule. Negatives are distinct surfaces.
    """
    rng = random.Random(seed)
    pairs: List[Tuple[str, str, int]] = []
    for base in _ENT_BASES:
        norm = normalize_text(base)
        variants = [
            base,
            base.upper() if base.isascii() else base,
            "  " + base + " ",
            base + ".",
            (base.title() if base.isalpha() and base.isascii() else base),
        ]
        for v in variants[1:]:
            pairs.append((base, v, 1))
        _ = norm
    # negatives
    for i, a in enumerate(_ENT_BASES):
        for b in _ENT_BASES[i + 1 :]:
            pairs.append((a, b, 0))
    rng.shuffle(pairs)
    return pairs


def _script_sig(text: str) -> str:
    seen: List[str] = []
    for ch in text:
        if ch.isalnum():
            s = script_of(ch)
            if s not in seen:
                seen.append(s)
    return "|".join(sorted(seen))


def train_entity_scorer(settings: Settings, fb: FeatureBuilder, pairs: Sequence[Tuple[str, str, int]],
                        epochs: int = 400, lr: float = 0.25, l2: float = 1e-4) -> EntityMergeScorer:
    scorer = EntityMergeScorer()
    feats: List[List[float]] = []
    labels: List[float] = []
    for a, b, y in pairs:
        na, nb = normalize_text(a), normalize_text(b)
        va, vb = fb.backend.encode([na, nb])
        f = EntityMergeScorer.features(
            cos=cosine(va, vb),
            exact=(na == nb),
            ngram_jac=jaccard(char_ngrams(na, 3), char_ngrams(nb, 3)),
            same_type=True,
            len_ratio=(min(len(na), len(nb)) / max(len(na), len(nb))) if na and nb else 0.0,
            script_match=(_script_sig(na) == _script_sig(nb)),
        )
        feats.append(f)
        labels.append(float(y))
    w = list(scorer.w)
    b = scorer.b
    n = len(feats)
    for ep in range(epochs):
        order = list(range(n))
        random.Random(ep).shuffle(order)
        total = 0.0
        for i in order:
            z = sum(wi * fi for wi, fi in zip(w, feats[i])) + b
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            g = p - labels[i]
            for j in range(len(w)):
                w[j] -= lr * (g * feats[i][j] + l2 * w[j])
            b -= lr * g
            total += -(labels[i] * math.log(max(1e-9, p)) + (1 - labels[i]) * math.log(max(1e-9, 1 - p)))
        if ep % max(1, epochs // 5) == 0 or ep == epochs - 1:
            correct = 0
            for f, y in zip(feats, labels):
                z = sum(wi * fi for wi, fi in zip(w, f)) + b
                p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
                if (p >= 0.5) == (y >= 0.5):
                    correct += 1
            print(f"  [entity] epoch {ep:4d}  loss={total / n:.4f}  acc={correct / n:.3f}")
    scorer.w = w
    scorer.b = b
    scorer.backend = "linear-lite(trained)"
    return scorer


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_lite_head(head: CognitiveActHead, path: Path) -> None:
    payload = {
        "dim": head.dim,
        "act_names": head.act_names,
        "act_W": head.act_W,
        "act_b": head.act_b,
        "pol_w": head.pol_w,
        "pol_b": head.pol_b,
        "modal_W": head.modal_W,
        "modal_b": head.modal_b,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def save_torch_head(blob: Dict[str, Any], path: Path) -> None:
    import torch

    torch.save(blob, path)


def save_entity_scorer(scorer: EntityMergeScorer, path: Path) -> None:
    path.write_text(json.dumps({"w": scorer.w, "b": scorer.b}), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Train Neural H-CRAB heads (zero-token, offline).")
    ap.add_argument("--models-dir", default=None, help="output directory (default: settings.models_dir)")
    ap.add_argument("--data", default=None, help="optional JSONL act dataset")
    ap.add_argument("--backend", choices=["auto", "lite", "torch"], default="auto")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--entity-epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)

    settings = get_settings()
    if args.models_dir:
        settings.models_dir = args.models_dir
    settings.ensure_dirs()
    out = Path(settings.models_dir)

    print("Neural H-CRAB head trainer")
    print(f"  models_dir : {out}")

    fb = FeatureBuilder(settings)
    print(f"  backend    : {fb.backend.name}:{fb.dim}d")

    rows = load_dataset(args.data) if args.data else build_synthetic_act_dataset(args.seed)
    print(f"  act rows   : {len(rows)}")

    act_names = list(ACTS)
    act_idx = {a: i for i, a in enumerate(act_names)}
    modal_idx = {m: i for i, m in enumerate(MODALS)}

    use_torch = False
    if args.backend in ("auto", "torch"):
        try:
            import torch  # noqa: F401

            use_torch = True
        except Exception:
            use_torch = False

    if use_torch and args.backend != "lite":
        blob = train_torch_head(settings, fb, rows, args.epochs, args.lr, args.seed)
        if blob is not None:
            save_torch_head(blob, out / settings.cognitive_act_head_torch)
            print(f"  saved      : {out / settings.cognitive_act_head_torch}")

    # Always (re)train the lite head too: it is the portable fallback and is what
    # runs on a bare CPU with no torch installed.
    head = CognitiveActHead(fb.dim)
    xs = [fb.vector(r["text"], r.get("prev")) for r in rows]
    ya = [act_idx.get(r["act"], act_idx["ASSERT"]) for r in rows]
    yp = [float(r.get("polarity", 1.0)) for r in rows]
    ym = [modal_idx.get(r.get("modal", "ASSERTED"), 0) for r in rows]
    # The linear head needs enough passes to separate the classes; below ~20
    # epochs the embeddings are under-fit and novel declaratives drift toward a
    # spurious speech-act (e.g. ASSERT -> DENY). Enforce a safe floor.
    lite_epochs = max(25, args.epochs)
    trainer = LiteActTrainer(head, lr=args.lr, seed=args.seed)
    trainer.fit(xs, ya, yp, ym, epochs=lite_epochs)
    save_lite_head(head, out / settings.cognitive_act_head_lite)
    print(f"  saved      : {out / settings.cognitive_act_head_lite}  "
          f"(final act_acc={trainer.accuracy(xs, ya):.3f})")

    # entity-merge scorer
    pairs = build_entity_pairs(args.seed)
    scorer = train_entity_scorer(settings, fb, pairs, epochs=args.entity_epochs)
    save_entity_scorer(scorer, out / settings.entity_merge_head_lite)
    print(f"  saved      : {out / settings.entity_merge_head_lite}")

    print("done. 0 LLM tokens consumed (offline, deterministic given --seed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
