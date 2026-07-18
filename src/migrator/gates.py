"""Approval gates and policy controls.

"Give authority to the harness" does not mean no human — it means humans
handle the risky diffs and the exceptions. Validation is deterministic;
the Executor never trusts the Coder's plan.
"""
from __future__ import annotations

import re
from typing import Callable

from .contracts import Diff, PatchProposal, SymbolRef


class RiskAssessor:
    """Deterministic risk assessment — does not trust the model's self-evaluation."""

    def __init__(self, high_risk_patterns: list[str] | None = None) -> None:
        self.patterns = high_risk_patterns or [
            "public API",
            "deletion",
            "schema/migration",
            "auth",
            "dependency version bump",
        ]
        self._file_patterns: list[re.Pattern] = [
            re.compile(r"(schema|migration|\.sql$)", re.I),
            re.compile(r"(auth|security|credential|password|token)", re.I),
            re.compile(r"(package\.json|requirements\.txt|go\.mod|Cargo\.toml|pom\.xml)", re.I),
            re.compile(r"(api|endpoint|route|controller|handler)", re.I),
        ]

    def assess_unit(self, unit: SymbolRef) -> tuple[bool, list[str]]:
        """Pre-translation risk check: high-risk unit kind or file path.

        Used before burning a model-call budget on a cold unit that has no
        translation-memory support."""
        reasons: list[str] = []
        kind = unit.kind.lower()
        if kind in ("api", "endpoint", "route", "controller", "handler"):
            reasons.append(f"public API change: unit kind is {unit.kind}")
        for pat in self._file_patterns:
            if pat.search(unit.file_path):
                reasons.append(f"high-risk file pattern: {unit.file_path}")
        return (len(reasons) > 0, reasons)

    def assess(
        self,
        unit: SymbolRef,
        files_changed: list[Diff],
        model_says_high_risk: bool = False,
        model_risk_reasons: list[str] | None = None,
    ) -> tuple[bool, list[str]]:
        reasons: list[str] = []

        # Check for deletions
        for f in files_changed:
            if f.change_type == "delete":
                reasons.append("deletion: file deletion is high-risk")

        # Check file paths against risk patterns
        for f in files_changed:
            for pat in self._file_patterns:
                if pat.search(f.file_path):
                    reasons.append(f"high-risk file pattern: {f.file_path}")

        # Check unit kind
        kind = unit.kind.lower()
        if kind in ("api", "endpoint", "route", "controller", "handler"):
            reasons.append(f"public API change: unit kind is {unit.kind}")

        # Incorporate model's assessment (but don't blindly trust it)
        if model_says_high_risk and model_risk_reasons:
            for r in model_risk_reasons:
                if r not in reasons:
                    reasons.append(f"model-flagged: {r}")

        return (len(reasons) > 0, reasons)


class ApprovalGate:
    """Human approval gate for high-risk diffs."""

    def __init__(
        self,
        require_approval: bool = True,
        auto_merge_low_risk: bool = False,
        approval_callback: Callable[[PatchProposal], bool] | None = None,
    ) -> None:
        self.require_approval = require_approval
        self.auto_merge_low_risk = auto_merge_low_risk
        self.approval_callback = approval_callback

    def check(self, proposal: PatchProposal) -> tuple[bool, str]:
        """Returns (approved, message)."""
        if not proposal.high_risk:
            if self.auto_merge_low_risk:
                return True, "auto-merged (low risk)"
            return True, "low risk — no gate required"

        if not self.require_approval:
            return True, "approval not required by policy"

        if self.approval_callback:
            approved = self.approval_callback(proposal)
            return approved, "approved by human" if approved else "rejected by human"

        return False, "high-risk diff requires human approval — no callback configured"

    def set_callback(self, cb: Callable[[PatchProposal], bool]) -> None:
        self.approval_callback = cb
