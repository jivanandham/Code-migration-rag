"""Tests for risk assessment and approval gates."""
import pytest
from migrator.contracts import SymbolRef, Diff, PatchProposal
from migrator.gates import RiskAssessor, ApprovalGate


def test_risk_deletion():
    assessor = RiskAssessor()
    unit = SymbolRef(name="foo", kind="function", file_path="src.py")
    diffs = [Diff(file_path="old.py", change_type="delete", content="")]
    high_risk, reasons = assessor.assess(unit, diffs)
    assert high_risk is True
    assert any("deletion" in r for r in reasons)


def test_risk_schema_file():
    assessor = RiskAssessor()
    unit = SymbolRef(name="migration", kind="function", file_path="db.py")
    diffs = [Diff(file_path="schema/migration.sql", change_type="create", content="ALTER TABLE...")]
    high_risk, reasons = assessor.assess(unit, diffs)
    assert high_risk is True


def test_risk_auth_file():
    assessor = RiskAssessor()
    unit = SymbolRef(name="login", kind="function", file_path="auth.py")
    diffs = [Diff(file_path="auth/login.py", change_type="modify", content="def login(): pass")]
    high_risk, reasons = assessor.assess(unit, diffs)
    assert high_risk is True


def test_risk_low_risk_function():
    assessor = RiskAssessor()
    unit = SymbolRef(name="helper", kind="function", file_path="utils.py")
    diffs = [Diff(file_path="utils/helper.ts", change_type="create", content="export const x = 1;")]
    high_risk, reasons = assessor.assess(unit, diffs)
    assert high_risk is False


def test_approval_gate_low_risk():
    gate = ApprovalGate(require_approval=True)
    proposal = PatchProposal(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
        files_changed=[Diff(file_path="out.ts", change_type="create", content="x")],
        high_risk=False,
    )
    approved, msg = gate.check(proposal)
    assert approved is True


def test_approval_gate_high_risk_no_callback():
    gate = ApprovalGate(require_approval=True)
    proposal = PatchProposal(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
        files_changed=[Diff(file_path="out.ts", change_type="create", content="x")],
        high_risk=True,
    )
    approved, msg = gate.check(proposal)
    assert approved is False
    assert "human approval" in msg


def test_approval_gate_high_risk_with_callback():
    gate = ApprovalGate(require_approval=True, approval_callback=lambda p: True)
    proposal = PatchProposal(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
        files_changed=[Diff(file_path="out.ts", change_type="create", content="x")],
        high_risk=True,
    )
    approved, msg = gate.check(proposal)
    assert approved is True


def test_approval_gate_no_approval_required():
    gate = ApprovalGate(require_approval=False)
    proposal = PatchProposal(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
        files_changed=[Diff(file_path="out.ts", change_type="create", content="x")],
        high_risk=True,
    )
    approved, msg = gate.check(proposal)
    assert approved is True
