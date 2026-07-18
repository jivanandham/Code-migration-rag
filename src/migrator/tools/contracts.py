"""Tool contracts and boundaries — split by risk.

READ tools are low risk and safe to call freely.
EXECUTE tools are sandboxed with no host/prod access.
WRITE tools are high risk and need validation + human approval.
"""
from __future__ import annotations

from typing import Any, Callable

from ..contracts import Mapping, SymbolRef, TestReport
from ..graph.code_graph import CodeGraph


# ── READ tools — low risk ────────────────────────────────────────────────

def read_file(path: str) -> str:
    """Read a file's contents. Safe to call freely."""
    from pathlib import Path
    p = Path(path)
    if not p.exists():
        return ""
    return p.read_text()


def get_neighbors(graph: CodeGraph, symbol: SymbolRef | str) -> list[dict]:
    """Get graph neighbors of a symbol. Low risk — read only."""
    nodes = graph.get_neighbors(symbol)
    return [
        {"id": n.id, "label": n.label, "name": n.properties.get("name", ""), "kind": n.properties.get("kind", "")}
        for n in nodes
    ]


def retrieve_mappings(graph: CodeGraph, construct_kind: str | None = None) -> list[Mapping]:
    """Retrieve translation-memory mappings. Low risk — read only."""
    return graph.find_mappings(construct_kind=construct_kind)


# ── EXECUTE tools — sandboxed ────────────────────────────────────────────

def run_tests(sandbox, diff) -> TestReport:
    """Run tests in the sandbox. Isolated, no host/prod access."""
    from ..contracts import Diff, PatchProposal
    proposal = PatchProposal(unit=SymbolRef(name="unknown", kind="function", file_path=""), files_changed=diff)
    sandbox.apply(proposal)
    return sandbox.run_tests()


# ── WRITE tools — high risk ──────────────────────────────────────────────

class HighRiskTool:
    """Decorator/marker for high-risk tools that need validation + approval."""

    def __init__(self, fn: Callable, requires_confirmation: bool = True) -> None:
        self.fn = fn
        self.requires_confirmation = requires_confirmation
        self.__name__ = getattr(fn, "__name__", "high_risk_tool")

    def __call__(self, *args, confirmation_token: str | None = None, **kwargs) -> Any:
        if self.requires_confirmation and not confirmation_token:
            raise PermissionError(f"{self.__name__} requires a confirmation token")
        return self.fn(*args, **kwargs)


def _write_target_file(path: str, content: str) -> dict:
    """Write content to a target file. HIGH RISK — needs confirmation."""
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return {"path": str(p), "bytes_written": len(content)}


def _open_pull_request(branch: str, diffs: list[dict]) -> dict:
    """Open a pull request. HIGH RISK — needs confirmation."""
    return {"branch": branch, "files_changed": len(diffs), "pr_url": "pending"}


write_target_file = HighRiskTool(_write_target_file)
open_pull_request = HighRiskTool(_open_pull_request)
