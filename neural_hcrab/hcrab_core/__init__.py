"""Core engine modules for Neural H-CRAB."""

from .chat_session import NeuralHCrabSession
from .compiler import ContextCompiler
from .engine import NeuralHCrabEngine
from .hypergraph import (
    BitemporalHypergraph,
    ByteBudgetedLRUCache,
    EntityResolver,
    NLIStateMachine,
)
from .perception import (
    CognitiveActHead,
    HashedNgramBackend,
    PerceptionPipeline,
    get_embedding_backend,
)
from .schemas import (
    ACTS,
    NLI_STATES,
    ContextPacket,
    EntitySpan,
    Hyperedge,
    Proposition,
    TurnResult,
)

__all__ = [
    "ContextCompiler",
    "NeuralHCrabEngine",
    "NeuralHCrabSession",
    "BitemporalHypergraph",
    "ByteBudgetedLRUCache",
    "EntityResolver",
    "NLIStateMachine",
    "CognitiveActHead",
    "HashedNgramBackend",
    "PerceptionPipeline",
    "get_embedding_backend",
    "ACTS",
    "NLI_STATES",
    "ContextPacket",
    "EntitySpan",
    "Hyperedge",
    "Proposition",
    "TurnResult",
]
