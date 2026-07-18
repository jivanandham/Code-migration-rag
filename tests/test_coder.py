"""Tests for the Coder agent failure feedback rendering."""
from __future__ import annotations

from migrator.agents.coder import Coder
from migrator.contracts import TestReport, TestResult, TestStatus


def test_coder_render_failure_tail_truncation():
    """Assert that _render_failure keeps the diagnostic tail of stderr, not the head."""
    # Create a long stderr where the diagnostic error is at the very end
    preamble_start = "PreambleStart: Setting up test environment..."
    preamble_body = "Preamble framework setup info...\n" * 150  # ~4800 characters
    expected_error = "Error: Expected 42, but got 100 at line 45."
    stderr = preamble_start + preamble_body + expected_error

    report = TestReport(
        passed=False,
        compile_ok=False,
        typecheck_ok=False,
        tests=[TestResult(name="test_math", status=TestStatus.FAIL, message="Math error")],
        stderr=stderr,
    )

    rendered = Coder._render_failure(report)
    
    # The rendered output must include the diagnostic tail and not the preamble head
    assert "Compilation FAILED." in rendered
    assert "Typecheck FAILED." in rendered
    assert "test_math: Math error" in rendered
    assert expected_error in rendered
    assert preamble_start not in rendered
