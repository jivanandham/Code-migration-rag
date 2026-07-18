"""Retriever agent: wraps the hybrid retrieval layer and returns RetrievedContext.

Graph-RAG payoff: retrieves dependency-connected context (neighbors + mappings),
not just look-alike code.
"""
from __future__ import annotations

from ..contracts import Mapping, RetrievedContext, SymbolRef
from ..retrieval.hybrid import Retriever


class RetrieverAgent:
    """Agent that retrieves context for a unit via hybrid + graph + mappings."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def retrieve(self, unit: SymbolRef, unit_code: str = "") -> RetrievedContext:
        return self.retriever.retrieve(unit, unit_code)

    def index_mappings(self, mappings: list[Mapping]) -> None:
        """Incrementally index newly learned mappings so later units in the
        same run can retrieve them (the system gets better as it goes)."""
        self.retriever.index_mappings(mappings)
