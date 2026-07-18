"""Reviewer agent: reviews accepted migrations and records mappings.

On green tests, the Reviewer records the mapping into the translation memory
and logs the trace. High-risk diffs pass through an approval gate.
"""
from __future__ import annotations

from ..contracts import Mapping, PatchProposal, SymbolRef, TestReport
from ..graph.code_graph import CodeGraph


class Reviewer:
    """Reviews migrated units and records learned mappings."""

    def __init__(self, graph: CodeGraph) -> None:
        self.graph = graph

    def review_and_record(
        self,
        proposal: PatchProposal,
        test_report: TestReport,
        source_language: str = "",
        target_language: str = "",
    ) -> Mapping:
        """Record the accepted migration as a mapping in the translation memory."""
        source_construct = proposal.unit.signature or proposal.unit.name
        target_construct = ""
        for f in proposal.files_changed:
            if f.change_type != "delete":
                target_construct += f.content + "\n"

        mapping = Mapping(
            id=CodeGraph.make_mapping_id(source_construct, target_construct[:200]),
            source_construct=source_construct,
            target_construct=target_construct.strip(),
            source_symbol=proposal.unit,
            target_symbol=None,
            construct_kind=proposal.unit.kind,
            source_language=source_language,
            target_language=target_language,
            rationale=proposal.rationale,
            accepted=True,
            metadata={
                # Full diffs so an identical construct can be replayed from
                # cache without a model call (translation memory = cache)
                "files_changed": [d.model_dump() for d in proposal.files_changed],
            },
        )
        self.graph.record_mapping(mapping)
        return mapping

    def should_gate(self, proposal: PatchProposal) -> bool:
        """Determine if this proposal needs human approval."""
        return proposal.high_risk
