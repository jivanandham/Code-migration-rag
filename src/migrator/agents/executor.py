"""Executor agent: applies a PatchProposal in a sandbox and runs tests.

The Executor never trusts the Coder's plan. Tests are the source of truth.
The sandbox has least privilege — no production credentials, no network to prod.
"""
from __future__ import annotations

from ..contracts import PatchProposal, TestReport
from ..sandbox.verifier import SandboxVerifier
from ..sandbox.workspace import UnsafePathError


class Executor:
    """Applies proposals in a sandbox and returns machine-readable test reports."""

    def __init__(self, verifier: SandboxVerifier) -> None:
        self.verifier = verifier

    def execute(self, proposal: PatchProposal) -> TestReport:
        """Apply the proposal in the sandbox and run verification."""
        try:
            self.verifier.apply(proposal)
            return self.verifier.run_tests()
        except UnsafePathError as e:
            return TestReport(passed=False, stderr=f"Refused to apply the proposal: {e}")
        finally:
            cleanup = getattr(self.verifier, "cleanup", None)
            if cleanup is not None:
                cleanup()
