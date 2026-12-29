"""Workflow state management — low-latency store for the migration loop.

Kept separate from the graph DB and retrieval index. Stores per-unit
status, retry counts, last test result, and confirmation status.
"""
from __future__ import annotations

import threading
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable

from .contracts import (
    MigrationState,
    PatchProposal,
    SymbolRef,
    TestReport,
    UnitState,
    UnitStatus,
)


class StateStore:
    """In-memory workflow state with optional JSON persistence for crash resume.

    Thread-safe: all mutations are guarded by an RLock so concurrent unit
    migrations can update state without corrupting shared structures.
    """

    def __init__(self, persist_dir: str | None = None) -> None:
        self._states: dict[str, MigrationState] = {}
        self.listener: Callable[[UnitState], None] | None = None  # told about every unit change
        self._persist_dir = Path(persist_dir) if persist_dir else None
        self._lock = threading.RLock()
        if self._persist_dir:
            self._persist_dir.mkdir(parents=True, exist_ok=True)

    def _persist(self, run_id: str) -> None:
        if not self._persist_dir:
            return
        state = self._states.get(run_id)
        if state:
            path = self._persist_dir / f"run_{run_id}.json"
            path.write_text(state.model_dump_json(indent=2))

    def load_run(self, run_id: str) -> MigrationState | None:
        """Load a persisted run from disk (for crash resume)."""
        with self._lock:
            if not self._persist_dir:
                return None
            path = self._persist_dir / f"run_{run_id}.json"
            if not path.exists():
                return None
            state = MigrationState.model_validate_json(path.read_text())
            self._states[state.run_id] = state
            return state

    def list_persisted_runs(self) -> list[str]:
        if not self._persist_dir:
            return []
        return sorted(
            p.stem.removeprefix("run_")
            for p in self._persist_dir.glob("run_*.json")
        )

    def init_run(
        self,
        source_language: str,
        target_language: str,
        units: list[SymbolRef],
        **details,
    ) -> MigrationState:
        with self._lock:
            run_id = uuid.uuid4().hex[:12]
            state = MigrationState(
                run_id=run_id,
                source_language=source_language,
                target_language=target_language,
                units=[UnitState(unit=u) for u in units],
                **details,
            )
            self._states[run_id] = state
            self._persist(run_id)
            return state

    def get(self, run_id: str) -> MigrationState | None:
        with self._lock:
            return self._states.get(run_id)

    def get_unit(self, run_id: str, unit_id: str) -> UnitState | None:
        with self._lock:
            state = self._states.get(run_id)
            if not state:
                return None
            for u in state.units:
                if u.unit.qualified_name == unit_id or u.unit.name == unit_id:
                    return u
            return None

    def update_unit(self, run_id: str, unit_id: str, **kwargs) -> UnitState | None:
        with self._lock:
            unit = self.get_unit(run_id, unit_id)
            if not unit:
                return None
            for k, v in kwargs.items():
                if k == "status":
                    unit.status = UnitStatus(v)
                elif hasattr(unit, k):
                    setattr(unit, k, v)
            self._persist(run_id)
            self._notify(unit)
            return unit

    def _notify(self, unit: UnitState | None) -> None:
        if unit and self.listener:
            self.listener(unit)

    def finish(self, run_id: str) -> None:
        with self._lock:
            self._states[run_id].completed_at = datetime.now()
            self._persist(run_id)

    def add_unit_cost(self, run_id: str, unit_id: str, cost: float, model: str = "") -> None:
        """Accumulate per-unit cost and record which models were used."""
        with self._lock:
            unit = self.get_unit(run_id, unit_id)
            state = self._states.get(run_id)
            if unit:
                unit.cost_incurred += cost
                if model and model not in unit.models_used:
                    unit.models_used.append(model)
            if state:
                state.total_cost += cost
            self._persist(run_id)
            self._notify(unit)

    def mark_migrated(self, run_id: str, unit_id: str) -> None:
        with self._lock:
            state = self._states.get(run_id)
            unit = self.get_unit(run_id, unit_id)
            if unit and state:
                unit.status = UnitStatus.MIGRATED
                state.migrated_units.add(unit_id)
            self._persist(run_id)
            self._notify(unit)

    def mark_escalated(self, run_id: str, unit_id: str) -> None:
        with self._lock:
            unit = self.get_unit(run_id, unit_id)
            if unit:
                unit.status = UnitStatus.ESCALATED
            self._persist(run_id)
            self._notify(unit)

    def add_cost(self, run_id: str, cost: float) -> None:
        with self._lock:
            state = self._states.get(run_id)
            if state:
                state.total_cost += cost
            self._persist(run_id)

    def pending_units(self, run_id: str) -> list[UnitState]:
        with self._lock:
            state = self._states.get(run_id)
            if not state:
                return []
            return [u for u in state.units if u.status in (UnitStatus.PENDING, UnitStatus.IN_PROGRESS)]

    def summary(self, run_id: str) -> dict[str, int | float]:
        with self._lock:
            state = self._states.get(run_id)
            if not state:
                return {}
            counts: dict[str, int | float] = defaultdict(int)
            for u in state.units:
                counts[u.status.value] += 1
            counts["total_cost"] = state.total_cost
            counts["total_units"] = len(state.units)
            return dict(counts)
