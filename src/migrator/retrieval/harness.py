"""Retrieval evaluation harness — makes retrieval tuning measurable.

Computes recall@k and MRR over a fixture set of (query, expected mapping ids)
cases so RRF weights / rerank changes can be compared rather than guessed at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .hybrid import Retriever
from ..contracts import SymbolRef


@dataclass
class RetrievalCase:
    """One eval case: a query unit and the mapping ids it should surface."""
    name: str
    query_code: str
    expected_mapping_ids: list[str] = field(default_factory=list)
    unit: SymbolRef | None = None


@dataclass
class RetrievalEvalResult:
    total_cases: int = 0
    recall_at_k: float = 0.0
    mrr: float = 0.0
    k: int = 5
    per_case: list[dict[str, Any]] = field(default_factory=list)


def evaluate_retrieval(
    retriever: Retriever,
    cases: list[RetrievalCase],
    k: int = 5,
) -> RetrievalEvalResult:
    """Run all cases through the retriever and score mapping recall@k and MRR."""
    result = RetrievalEvalResult(total_cases=len(cases), k=k)
    if not cases:
        return result

    recall_hits = 0.0
    mrr_sum = 0.0
    for case in cases:
        unit = case.unit or SymbolRef(name=case.name, kind="function", file_path="")
        ctx = retriever.retrieve(unit, unit_code=case.query_code)
        retrieved_ids = [m.id for m in ctx.mappings[:k]]

        expected = set(case.expected_mapping_ids)
        found = expected & set(retrieved_ids)
        case_recall = len(found) / len(expected) if expected else 1.0
        recall_hits += case_recall

        # MRR: rank of the first relevant result
        rr = 0.0
        for rank, mid in enumerate(retrieved_ids):
            if mid in expected:
                rr = 1.0 / (rank + 1)
                break
        mrr_sum += rr

        result.per_case.append({
            "name": case.name,
            "recall": case_recall,
            "reciprocal_rank": rr,
            "retrieved": retrieved_ids,
            "expected": sorted(expected),
        })

    result.recall_at_k = recall_hits / len(cases)
    result.mrr = mrr_sum / len(cases)
    return result
