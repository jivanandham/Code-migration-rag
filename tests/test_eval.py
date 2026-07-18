"""Tests for the evaluation layer."""
import pytest
from migrator.contracts import (
    MigrationState, UnitState, SymbolRef, UnitStatus,
    PatchProposal, TestReport, MappingRef,
)
from migrator.eval.evaluator import Evaluator
from migrator.observability import TraceLogger


def test_evaluate_empty_run():
    state = MigrationState(run_id="r1", source_language="python", target_language="typescript")
    tracer = TraceLogger(trace_dir="/tmp/eval_test")
    evaluator = Evaluator(tracer)
    result = evaluator.evaluate_run(state)
    assert result.total_units == 0
    assert result.autonomous_rate == 0.0


def test_evaluate_migrated_unit():
    state = MigrationState(run_id="r1", source_language="python", target_language="typescript")
    unit = UnitState(
        unit=SymbolRef(name="foo", kind="function", file_path="src.py", qualified_name="foo"),
        status=UnitStatus.MIGRATED,
        last_proposal=PatchProposal(
            unit=SymbolRef(name="foo", kind="function", file_path="src.py"),
            files_changed=[],
            mappings_used=[MappingRef(mapping_id="m1", source_construct="a", target_construct="b")],
        ),
        last_test_report=TestReport(passed=True, compile_ok=True, typecheck_ok=True),
    )
    state.units.append(unit)

    tracer = TraceLogger(trace_dir="/tmp/eval_test2")
    evaluator = Evaluator(tracer)
    result = evaluator.evaluate_run(state)
    assert result.migrated_count == 1
    assert result.autonomous_rate == 1.0
    assert result.mapping_hit_rate == 1.0
    assert result.test_pass_rate == 1.0


def test_evaluate_escalated_unit():
    state = MigrationState(run_id="r1", source_language="python", target_language="typescript")
    unit = UnitState(
        unit=SymbolRef(name="bar", kind="function", file_path="src.py", qualified_name="bar"),
        status=UnitStatus.ESCALATED,
        retry_count=3,
    )
    state.units.append(unit)

    tracer = TraceLogger(trace_dir="/tmp/eval_test3")
    evaluator = Evaluator(tracer)
    result = evaluator.evaluate_run(state)
    assert result.escalated_count == 1
    assert result.escalation_rate == 1.0
    assert result.avg_retries_per_unit == 3.0


def test_load_testset(tmp_path):
    testset = tmp_path / "cases.yaml"
    testset.write_text("""
- name: test1
  category: clean
- name: test2
  category: idiomatic
""")
    cases = Evaluator.load_testset(str(testset))
    assert len(cases) == 2
    assert cases[0]["name"] == "test1"
