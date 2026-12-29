"""Runs one migration at a time in the background and records what happens."""
from __future__ import annotations

import difflib
import threading
from pathlib import Path
from typing import Any

from ..config import Config
from ..contracts import MigrationState, PatchProposal, TraceEntry, UnitState
from ..observability import TraceLogger, mask_secrets
from ..sandbox.workspace import TargetWorkspace
from ..service import Migration, Request, SetupError, prepare, state_dir
from ..state import StateStore


class RunError(Exception):
    """The request does not fit the current run."""


def unit_id(unit: UnitState) -> str:
    return unit.unit.qualified_name or unit.unit.name


def unit_view(unit: UnitState) -> dict[str, Any]:
    return {
        "id": unit_id(unit),
        "name": unit.unit.name,
        "kind": unit.unit.kind,
        "file": unit.unit.file_path,
        "status": unit.status.value,
        "retries": unit.retry_count,
        "cost": unit.cost_incurred,
        "decision": unit.confirmation_status,
        "files": [d.file_path for d in unit.last_proposal.files_changed] if unit.last_proposal else [],
    }


def step_view(entry: TraceEntry) -> dict[str, Any]:
    ok = True
    if entry.step == "verify":
        ok = bool(entry.test_report and entry.test_report.passed)
    elif entry.step == "code_review":
        ok = entry.result_summary.startswith("approved")
    elif entry.step == "escalate" or entry.result_summary.startswith("Unusable reply"):
        ok = False
    elif entry.step == "review":
        ok = "rejected" not in entry.result_summary and "requires" not in entry.result_summary
    return {
        "unit": entry.unit_id, "step": entry.step, "at": entry.timestamp.timestamp(), "ok": ok,
        "summary": entry.result_summary, "model": entry.model, "attempt": entry.retries,
        "tokens_in": entry.tokens_in, "tokens_out": entry.tokens_out, "cost": entry.cost,
    }


def unit_detail(state: MigrationState, uid: str, entries: list[TraceEntry]) -> dict[str, Any]:
    unit = next((u for u in state.units if unit_id(u) == uid), None)
    if unit is None:
        raise RunError(f"No unit called {uid} in this run")
    files = []
    workspace = TargetWorkspace(state.target_dir) if state.target_dir else None
    for d in unit.last_proposal.files_changed if unit.last_proposal else []:
        written = unit.status.value == "migrated"
        before = (workspace.read(d.file_path) or "") if workspace and not written else ""
        after = "" if d.change_type == "delete" else d.content
        files.append({
            "path": d.file_path, "change": d.change_type, "content": d.content,
            "diff": [] if written else list(difflib.unified_diff(
                before.splitlines(), after.splitlines(), lineterm="", n=3))[2:],
        })
    entries = [e for e in entries if e.unit_id == uid]
    context = next((e.metadata for e in reversed(entries) if e.step == "retrieve"), {})
    return {
        **unit_view(unit),
        "source": unit.unit.code,
        "changes": files,
        "rationale": unit.last_proposal.rationale if unit.last_proposal else "",
        "risks": unit.last_proposal.risk_reasons if unit.last_proposal else [],
        "review": unit.last_review.model_dump(mode="json", include={"status", "summary", "issues"})
        if unit.last_review else None,
        "tests": unit.last_test_report.model_dump(mode="json", include={"passed", "tests", "stdout", "stderr"})
        if unit.last_test_report else None,
        "context": context,
        "steps": [step_view(e) for e in entries],
    }


def state_view(state: MigrationState, entries: list[TraceEntry]) -> dict[str, Any]:
    return {
        "id": state.run_id,
        "source": state.source_dir, "target": state.target_dir,
        "lang": state.source_language, "target_lang": state.target_language,
        "cost": state.total_cost,
        "started_at": state.started_at.timestamp(),
        "ended_at": state.completed_at.timestamp() if state.completed_at else None,
        "units": [unit_view(u) for u in state.units],
        "dependencies": state.dependencies,
        "steps": [step_view(e) for e in entries],
    }


class Run:
    """The migration in progress, or the last one. Status is one of
    preparing, running, stopping, finished, stopped, failed."""

    def __init__(self, config: Config, request: Request) -> None:
        self.request = request
        self.status = "preparing"
        self.error = ""
        self.messages: list[str] = []
        self.events: list[dict[str, Any]] = []  # position + 1 is the event id
        self.current: dict[str, Any] | None = None  # step that is running now
        self.waiting = ""  # unit that waits for approval
        self.graph: dict[str, Any] = {"backend": "", "counts": {}}
        self._config = config
        self._migration: Migration | None = None
        self._state: MigrationState | None = None
        self._stop = threading.Event()
        self._answered = threading.Event()
        self._approved = False
        self._lock = threading.RLock()
        self._thread = threading.Thread(target=self._work, name="migration", daemon=True)
        self._thread.start()

    @property
    def active(self) -> bool:
        return self.status in ("preparing", "running", "stopping")

    # ── Worker thread ───────────────────────────────────────────────

    def _work(self) -> None:
        try:
            migration = prepare(
                self._config, self.request, say=self._say, approve=self._ask,
                on_event=self._on_event, stop=self._stop,
            )
            self._migration = migration
            self._update_graph()
            if self._stop.is_set():
                migration.graph.close()
                self._set_status("stopped")
                return
            migration.run()
            self._set_status("stopped" if self._stop.is_set() else "finished")
        except SetupError as e:
            self._set_status("failed", str(e))
        except Exception as e:  # shown to the user; the run cannot continue
            self._set_status("failed", f"{type(e).__name__}: {mask_secrets(str(e))[:1000]}")

    def _publish(self, kind: str, **data: Any) -> None:
        with self._lock:
            self.events.append({"type": kind, **data})

    def _set_status(self, status: str, error: str = "") -> None:
        with self._lock:
            self.status, self.error = status, error
            if not self.active:
                self.current, self.waiting = None, ""
            self._publish("status", status=status, error=error)

    def _say(self, message: str) -> None:
        with self._lock:
            self.messages.append(message)
            self._publish("message", text=message)

    def _on_event(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        with self._lock:
            if kind == "run":
                self._state = event["state"]
                self._publish("run", run=state_view(self._state, []))
                if not self._stop.is_set():
                    self._set_status("running")
            elif kind == "unit":
                cost = self._state.total_cost if self._state else 0.0
                self._publish("unit", unit=unit_view(event["unit"]), cost=cost)
            elif kind == "step_started":
                self.current = {"unit": event["unit_id"], "step": event["step"], "attempt": event["attempt"]}
                self._publish("step_started", current=self.current)
            elif kind == "step_done":
                self.current = None
                self._publish("step_done", step=step_view(event["entry"]))
        if kind == "step_done" and event["entry"].step in ("record", "escalate"):
            self._update_graph()

    def _update_graph(self) -> None:
        if self._migration:
            graph = self._migration.graph
            counts = graph.counts()
            with self._lock:
                self.graph = {"backend": graph.backend, "counts": counts, "error": graph.neo4j_error}
                self._publish("graph", graph=self.graph)

    def _ask(self, proposal: PatchProposal) -> bool:
        uid = proposal.unit.qualified_name or proposal.unit.name
        with self._lock:
            self._answered.clear()
            self._approved = False
            self.waiting = uid
            self._publish("waiting", unit=uid)
        while not self._answered.wait(0.2):
            if self._stop.is_set():
                break
        with self._lock:
            self.waiting = ""
            self._publish("waiting", unit="")
            return self._approved

    # ── Requests from the browser ───────────────────────────────────

    def answer(self, uid: str, approved: bool) -> None:
        with self._lock:
            if not uid or self.waiting != uid or self._answered.is_set():
                raise RunError("This change is not waiting for approval any more")
            self._approved = approved
            self._answered.set()

    def stop(self) -> None:
        with self._lock:
            if self.active:
                self._stop.set()
                self._set_status("stopping")

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            entries = self._migration.tracer.query() if self._migration else []
            view = state_view(self._state, entries) if self._state else {
                "id": "", "source": self.request.source, "target": self.request.target,
                "lang": self.request.lang, "target_lang": self.request.target_lang,
                "cost": 0.0, "started_at": None, "ended_at": None, "units": [], "dependencies": [], "steps": [],
            }
            return {
                **view, "status": self.status, "error": self.error, "messages": list(self.messages),
                "current": self.current, "waiting": self.waiting, "graph": self.graph, "last_event": len(self.events),
            }

    def detail(self, uid: str) -> dict[str, Any]:
        with self._lock:
            if self._state is None or self._migration is None:
                raise RunError("The run has not started yet")
            return unit_detail(self._state, uid, self._migration.tracer.query())


# ── Past runs ────────────────────────────────────────────────────────────

def _load(config: Config, run_id: str) -> tuple[MigrationState, list[TraceEntry]]:
    states = StateStore(persist_dir=str(state_dir(config)))
    if run_id not in states.list_persisted_runs():  # also keeps odd ids away from the file system
        raise RunError(f"No run {run_id}")
    state = states.load_run(run_id)
    assert state is not None
    entries = TraceLogger(trace_dir=config.observability.trace_dir).load_run(run_id)
    return state, sorted(entries, key=lambda e: e.timestamp)


def history(config: Config) -> list[dict[str, Any]]:
    states = StateStore(persist_dir=str(state_dir(config)))
    runs = []
    for run_id in states.list_persisted_runs():
        try:
            state = states.load_run(run_id)
        except ValueError:
            continue  # unreadable or from an incompatible version
        assert state is not None
        statuses = [u.status.value for u in state.units]
        runs.append({
            "id": run_id, "source": state.source_dir, "target": state.target_dir,
            "lang": state.source_language, "target_lang": state.target_language,
            "started_at": state.started_at.timestamp(), "cost": state.total_cost, "units": len(statuses),
            "migrated": statuses.count("migrated"), "needs_you": statuses.count("escalated"),
        })
    return sorted(runs, key=lambda r: -r["started_at"])


def past_run(config: Config, run_id: str) -> dict[str, Any]:
    state, entries = _load(config, run_id)
    unfinished = any(u.status.value in ("pending", "in_progress") for u in state.units)
    view = state_view(state, entries)
    for unit in view["units"]:
        if unit["status"] == "in_progress":  # cut off when the program ended; nothing works on it now
            unit["status"] = "pending"
    return {
        **view, "status": "stopped" if unfinished else "finished", "error": "", "messages": [],
        "current": None, "waiting": "", "graph": {"backend": "", "counts": {}}, "last_event": 0,
    }


def past_detail(config: Config, run_id: str, uid: str) -> dict[str, Any]:
    state, entries = _load(config, run_id)
    return unit_detail(state, uid, entries)


def subfolders(path: str) -> dict[str, Any]:
    """Folders for the folder picker."""
    folder = Path(path or Path.cwd()).expanduser().resolve()
    if not folder.is_dir():
        raise RunError(f"{folder} is not a folder")
    try:
        names = sorted((p.name for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".")), key=str.lower)
    except PermissionError as e:
        raise RunError(f"No permission to open {folder}") from e
    return {"path": str(folder), "parent": str(folder.parent) if folder.parent != folder else "", "folders": names}
