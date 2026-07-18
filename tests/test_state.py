"""Tests for workflow state management."""
import pytest
from migrator.contracts import SymbolRef, UnitStatus
from migrator.state import StateStore


def test_init_run():
    store = StateStore()
    units = [
        SymbolRef(name="foo", kind="function", file_path="a.py", qualified_name="foo"),
        SymbolRef(name="bar", kind="function", file_path="b.py", qualified_name="bar"),
    ]
    state = store.init_run("python", "typescript", units)
    assert state.run_id
    assert len(state.units) == 2
    assert state.units[0].status == UnitStatus.PENDING


def test_mark_migrated():
    store = StateStore()
    units = [SymbolRef(name="foo", kind="function", file_path="a.py", qualified_name="foo")]
    state = store.init_run("python", "typescript", units)
    store.mark_migrated(state.run_id, "foo")
    unit = store.get_unit(state.run_id, "foo")
    assert unit.status == UnitStatus.MIGRATED
    assert "foo" in state.migrated_units


def test_mark_escalated():
    store = StateStore()
    units = [SymbolRef(name="foo", kind="function", file_path="a.py", qualified_name="foo")]
    state = store.init_run("python", "typescript", units)
    store.mark_escalated(state.run_id, "foo")
    unit = store.get_unit(state.run_id, "foo")
    assert unit.status == UnitStatus.ESCALATED


def test_add_cost():
    store = StateStore()
    units = [SymbolRef(name="foo", kind="function", file_path="a.py", qualified_name="foo")]
    state = store.init_run("python", "typescript", units)
    store.add_cost(state.run_id, 0.05)
    store.add_cost(state.run_id, 0.03)
    assert state.total_cost == pytest.approx(0.08)


def test_pending_units():
    store = StateStore()
    units = [
        SymbolRef(name="a", kind="function", file_path="a.py", qualified_name="a"),
        SymbolRef(name="b", kind="function", file_path="b.py", qualified_name="b"),
    ]
    state = store.init_run("python", "typescript", units)
    store.mark_migrated(state.run_id, "a")
    pending = store.pending_units(state.run_id)
    assert len(pending) == 1
    assert pending[0].unit.name == "b"


def test_summary():
    store = StateStore()
    units = [
        SymbolRef(name="a", kind="function", file_path="a.py", qualified_name="a"),
        SymbolRef(name="b", kind="function", file_path="b.py", qualified_name="b"),
    ]
    state = store.init_run("python", "typescript", units)
    store.mark_migrated(state.run_id, "a")
    store.mark_escalated(state.run_id, "b")
    summary = store.summary(state.run_id)
    assert summary["migrated"] == 1
    assert summary["escalated"] == 1
    assert summary["total_units"] == 2
