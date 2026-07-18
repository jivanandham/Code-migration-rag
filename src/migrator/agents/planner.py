"""Planner agent: topologically sorts units by dependency, migrates leaves first.

Sequencing and gating are code, not agent reasoning. The Planner uses the
graph's topology to determine migration order so each unit's dependencies
are already migrated and testable when its turn comes.
"""
from __future__ import annotations

from ..contracts import SymbolRef
from ..graph.code_graph import CodeGraph


class Planner:
    """Plans migration order via topological sort (bottom-up strangler-fig)."""

    def __init__(self, graph: CodeGraph) -> None:
        self.graph = graph

    def plan(self, units: list[SymbolRef]) -> list[SymbolRef]:
        """Return units in dependency order — leaves first."""
        if not units:
            return []
        return self.graph.topological_sort(units)

    def next_pending(self, ordered: list[SymbolRef], migrated: set[str]) -> SymbolRef | None:
        """Pick the next unit to migrate from the ordered list."""
        for unit in ordered:
            key = unit.qualified_name or unit.name
            if key not in migrated:
                return unit
        return None

    def classify_complexity(self, unit: SymbolRef) -> str:
        """Classify a unit as 'mechanical' or 'idiomatic' for model routing.

        Uses graph structure: units with many callers/complex relations
        are more likely idiomatic.
        """
        neighbors = self.graph.get_neighbors(unit, depth=1)
        edge_count = len(self.graph.get_edges(unit))
        if len(neighbors) > 5 or edge_count > 8:
            return "idiomatic"
        kind = unit.kind.lower()
        if kind in ("async", "lifecycle", "method") and edge_count > 3:
            return "idiomatic"
        return "mechanical"
