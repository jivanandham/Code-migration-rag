"""Saves and loads what `mig observe` learned."""
from __future__ import annotations

import json
from pathlib import Path

from ..contracts import Mapping
from .code_graph import CodeGraph

FORMAT_VERSION = 2


class GraphStateError(ValueError):
    """The graph state file cannot be used."""


def save_graph_state(graph: CodeGraph, path: str | Path) -> None:
    # Embeddings are left out: they are only comparable to vectors from the
    # same model, so they are recomputed when the mappings are indexed.
    Path(path).write_text(json.dumps({
        "version": FORMAT_VERSION,
        "nodes": [n.model_dump(mode="json") for n in graph.all_nodes() if n.label != "Mapping"],
        "mappings": [m.model_dump(mode="json", exclude={"embedding"}) for m in graph.all_mappings()],
    }, indent=2))


def load_mappings(path: str | Path) -> list[Mapping]:
    """Load the translation memory from a graph state file."""
    try:
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict) or data.get("version") != FORMAT_VERSION:
            raise GraphStateError(
                f"{path} was written by an older version, which cut mappings to 200 characters. "
                "Run `mig observe` again to rebuild it."
            )
        return [Mapping.model_validate(m) for m in data.get("mappings", [])]
    except GraphStateError:
        raise
    except ValueError as e:  # bad JSON or a mapping that does not validate
        raise GraphStateError(f"{path} is not a valid graph state file: {e}") from e
