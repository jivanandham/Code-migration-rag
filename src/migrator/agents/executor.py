"""Executor agent: applies a PatchProposal in a sandbox and runs tests.

The Executor never trusts the Coder's plan. Tests are the source of truth.
The sandbox has least privilege — no production credentials, no network to prod.
"""
from __future__ import annotations

from ..contracts import PatchProposal, TestReport
from ..sandbox.verifier import SandboxVerifier


class Executor:
    """Applies proposals in a sandbox and returns machine-readable test reports."""

    def __init__(self, verifier: SandboxVerifier) -> None:
        self.verifier = verifier

    def execute(self, proposal: PatchProposal) -> TestReport:
        """Apply the proposal in the sandbox and run verification."""
        self.verifier.apply(proposal)
        return self.verifier.run_tests()
