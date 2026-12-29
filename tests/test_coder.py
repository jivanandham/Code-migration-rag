"""Tests for the Coder agent failure feedback rendering."""
from __future__ import annotations

import pytest

from migrator.agents.coder import Coder
from migrator.gates import RiskAssessor
from migrator.contracts import RetrievedContext, SymbolRef, TestReport, TestResult, TestStatus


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


class OneReply:
    """A model that always gives the same reply."""
    def __init__(self, reply):
        self.reply = reply
        self.cheap = self.strong = type("Model", (), {"model": "fake"})()

    def complete_json(self, messages, model_tier="cheap"):
        return self.reply


UNIT = SymbolRef(name="f", kind="function", file_path="a.py", qualified_name="a.f")


def translate(reply):
    return Coder(OneReply(reply), RiskAssessor()).translate(UNIT, RetrievedContext(unit=UNIT))


@pytest.mark.parametrize("extra", [
    {"diff": None},  # seen with a real model (Gemma 4 12B)
    {"diff": ["-a", "+b"]},
])
@pytest.mark.parametrize("notes", [
    {"mappings_used": None, "rationale": None, "risk_reasons": None, "high_risk": None},
    {"mappings_used": ["used the pattern above"], "risk_reasons": "none", "rationale": ["because"]},
])
def test_odd_optional_fields_do_not_cost_the_whole_reply(extra, notes):
    change = {"file_path": "a.js", "change_type": "create", "content": "code", **extra}
    proposal = translate({"files_changed": [change], **notes})
    assert proposal.files_changed[0].content == "code"
    assert not proposal.high_risk


def test_missing_code_is_still_an_unusable_reply():
    from migrator.llm.client import MalformedOutputError
    change = {"file_path": "a.js", "change_type": "create", "content": None}
    with pytest.raises(MalformedOutputError):
        translate({"files_changed": [change]})
