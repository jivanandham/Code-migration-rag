"""Tests for data contracts."""
import pytest
from migrator.contracts import (
    SymbolRef, Diff, Mapping, PatchProposal, TestReport,
    TestResult, TestStatus, UnitState, UnitStatus, MigrationState,
    GraphNode, GraphEdge, TraceEntry, RetrievedContext, MappingRef,
)


def test_symbol_ref():
    s = SymbolRef(name="foo", kind="function", file_path="src.py")
    assert s.name == "foo"
    assert s.kind == "function"
    assert s.line_start is None


def test_diff():
    d = Diff(file_path="out.ts", change_type="create", content="export const x = 1;")
    assert d.change_type == "create"
    assert "export" in d.content


def test_mapping():
    m = Mapping(
        id="abc123",
        source_construct="def foo(): pass",
        target_construct="function foo() {}",
        construct_kind="function",
        source_language="python",
        target_language="typescript",
    )
    assert m.accepted is True
    assert m.construct_kind == "function"


def test_patch_proposal():
    p = PatchProposal(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
        files_changed=[Diff(file_path="out.ts", change_type="create", content="x")],
        rationale="mechanical translation",
        high_risk=False,
    )
    assert len(p.files_changed) == 1
    assert p.high_risk is False


def test_test_report():
    r = TestReport(
        passed=True,
        compile_ok=True,
        typecheck_ok=True,
        tests=[TestResult(name="compile", status=TestStatus.PASS)],
        passed_count=1,
    )
    assert r.passed is True
    assert r.passed_count == 1


def test_unit_state():
    u = UnitState(unit=SymbolRef(name="foo", kind="function", file_path="src.py"))
    assert u.status == UnitStatus.PENDING
    assert u.retry_count == 0


def test_migration_state():
    s = MigrationState(run_id="r1", source_language="python", target_language="typescript")
    assert s.run_id == "r1"
    assert s.completed_at is None


def test_graph_node():
    n = GraphNode(id="n1", label="Function", properties={"name": "foo"})
    assert n.label == "Function"


def test_graph_edge():
    e = GraphEdge(source="n1", target="n2", relation="calls")
    assert e.relation == "calls"


def test_trace_entry():
    t = TraceEntry(run_id="r1", unit_id="u1", step="translate")
    assert t.step == "translate"


def test_retrieved_context():
    ctx = RetrievedContext(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
        source_code="def foo(): pass",
    )
    assert ctx.source_code == "def foo(): pass"
    assert ctx.mappings == []
