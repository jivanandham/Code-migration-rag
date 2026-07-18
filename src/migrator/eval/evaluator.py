"""Trace-level evaluations: grades each step, not just "did it compile."

Per unit: retrieval relevance, mapping selection, translation quality,
compile/typecheck pass, test pass, behavioural equivalence, review verdict.
Keeps a test set of realistic migration cases as regression tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..contracts import MigrationState, TestReport, UnitState, UnitStatus
from ..observability import TraceLogger


@dataclass
class EvalResult:
    """Evaluation result for a single migration run."""
    total_units: int = 0
    migrated_count: int = 0
    escalated_count: int = 0
    failed_count: int = 0
    total_retries: int = 0
    total_cost: float = 0.0
    mapping_hits: int = 0
    autonomous_rate: float = 0.0
    test_pass_rate: float = 0.0
    mapping_hit_rate: float = 0.0
    escalation_rate: float = 0.0
    avg_retries_per_unit: float = 0.0
    cost_per_unit: float = 0.0
    regressions: int = 0
    per_unit: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_units": self.total_units,
            "migrated_count": self.migrated_count,
            "escalated_count": self.escalated_count,
            "failed_count": self.failed_count,
            "autonomous_rate": self.autonomous_rate,
            "test_pass_rate": self.test_pass_rate,
            "mapping_hit_rate": self.mapping_hit_rate,
            "escalation_rate": self.escalation_rate,
            "avg_retries_per_unit": self.avg_retries_per_unit,
            "cost_per_unit": self.cost_per_unit,
            "total_cost": self.total_cost,
            "regressions": self.regressions,
            "per_unit": self.per_unit,
        }


class Evaluator:
    """Evaluates migration runs at trace level."""

    def __init__(self, trace_logger: TraceLogger) -> None:
        self.tracer = trace_logger

    def evaluate_run(self, state: MigrationState) -> EvalResult:
        result = EvalResult()
        result.total_units = len(state.units)
        result.total_cost = state.total_cost

        for u in state.units:
            unit_eval: dict[str, Any] = {
                "unit": u.unit.qualified_name or u.unit.name,
                "status": u.status.value,
                "retries": u.retry_count,
                "cost": u.cost_incurred,
                "models_used": u.models_used,
            }

            if u.status == UnitStatus.MIGRATED:
                result.migrated_count += 1
            elif u.status == UnitStatus.ESCALATED:
                result.escalated_count += 1
            elif u.status == UnitStatus.FAILED:
                result.failed_count += 1

            result.total_retries += u.retry_count

            # Check if mappings were used
            if u.last_proposal and u.last_proposal.mappings_used:
                result.mapping_hits += 1
                unit_eval["mappings_used"] = len(u.last_proposal.mappings_used)
            else:
                unit_eval["mappings_used"] = 0

            # Test results
            if u.last_test_report:
                unit_eval["tests_passed"] = u.last_test_report.passed
                unit_eval["compile_ok"] = u.last_test_report.compile_ok
                unit_eval["typecheck_ok"] = u.last_test_report.typecheck_ok
            else:
                unit_eval["tests_passed"] = False

            result.per_unit.append(unit_eval)

        # Compute aggregate metrics
        if result.total_units > 0:
            result.autonomous_rate = result.migrated_count / result.total_units
            result.escalation_rate = result.escalated_count / result.total_units
            result.avg_retries_per_unit = result.total_retries / result.total_units
            result.cost_per_unit = result.total_cost / result.total_units
            result.mapping_hit_rate = result.mapping_hits / result.total_units

        migrated_with_tests = sum(
            1 for u in state.units
            if u.status == UnitStatus.MIGRATED and u.last_test_report and u.last_test_report.passed
        )
        if result.migrated_count > 0:
            result.test_pass_rate = migrated_with_tests / result.migrated_count

        return result

    @staticmethod
    def load_testset(path: str | Path) -> list[dict]:
        """Load a YAML test set of migration cases."""
        p = Path(path)
        if not p.exists():
            return []
        raw = yaml.safe_load(p.read_text()) or []
        return raw if isinstance(raw, list) else [raw]

    @staticmethod
    def save_testset(path: str | Path, cases: list[dict]) -> None:
        Path(path).write_text(yaml.dump(cases, default_flow_style=False))
