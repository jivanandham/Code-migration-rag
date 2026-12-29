"""Trace-level observability: logs the anatomy of every unit migration.

Logs models, prompt versions, unit id, run id, tools called, tokens in/out,
cost, retries, fallbacks, and test reports — so you can pinpoint where a
failure happened (retrieval, translation, compile, tests, or review).
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from .contracts import TraceEntry


SECRET_PATTERNS = [
    (re.compile(r"(sk-[a-zA-Z0-9]{20,})"), "sk-***"),
    (re.compile(r"(password\s*[:=]\s*\S+)", re.I), "password=***"),
    (re.compile(r"(token\s*[:=]\s*\S+)", re.I), "token=***"),
    (re.compile(r"(api[_-]?key\s*[:=]\s*\S+)", re.I), "api_key=***"),
    (re.compile(r"(Bearer\s+\S+)", re.I), "Bearer ***"),
]


def mask_secrets(text: str) -> str:
    for pattern, replacement in SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class TraceLogger:
    """Logs trace entries to disk and provides query access."""

    def __init__(self, trace_dir: str = "traces", mask: bool = True) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.mask = mask
        self._entries: list[TraceEntry] = []
        self.listener: Callable[[TraceEntry], None] | None = None  # told about every entry
        self._lock = threading.Lock()

    def log(self, entry: TraceEntry) -> None:
        with self._lock:
            if self.mask:
                entry.result_summary = mask_secrets(entry.result_summary)
                if entry.test_report:
                    entry.test_report.stdout = mask_secrets(entry.test_report.stdout)
                    entry.test_report.stderr = mask_secrets(entry.test_report.stderr)
                    for test in entry.test_report.tests:
                        test.message = mask_secrets(test.message)
            self._entries.append(entry)
            self._flush(entry)
        if self.listener:
            self.listener(entry)

    def log_step(
        self,
        run_id: str,
        unit_id: str,
        step: str,
        model: str = "",
        prompt_version: str = "",
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost: float = 0.0,
        retries: int = 0,
        tools_called: list[str] | None = None,
        result_summary: str = "",
        test_report: Any = None,
        metadata: dict | None = None,
    ) -> TraceEntry:
        entry = TraceEntry(
            run_id=run_id,
            unit_id=unit_id,
            step=step,
            model=model,
            prompt_version=prompt_version,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            retries=retries,
            tools_called=tools_called or [],
            result_summary=result_summary,
            test_report=test_report,
            metadata=metadata or {},
        )
        self.log(entry)
        return entry

    def _flush(self, entry: TraceEntry) -> None:
        unit = re.sub(r"[^\w.@-]+", "-", entry.unit_id)[:120]
        fname = f"{entry.run_id}_{unit}_{entry.step}_{datetime.now().strftime('%H%M%S%f')}.json"
        path = self.trace_dir / fname
        path.write_text(entry.model_dump_json(indent=2))

    def query(
        self,
        run_id: str | None = None,
        unit_id: str | None = None,
        step: str | None = None,
    ) -> list[TraceEntry]:
        results = []
        for e in self._entries:
            if run_id and e.run_id != run_id:
                continue
            if unit_id and e.unit_id != unit_id:
                continue
            if step and e.step != step:
                continue
            results.append(e)
        return results

    def load_run(self, run_id: str) -> list[TraceEntry]:
        """Load a past run's traces from disk so failed runs can be inspected
        after the process that produced them is gone."""
        entries: list[TraceEntry] = []
        for path in sorted(self.trace_dir.glob(f"{run_id}_*.json")):
            try:
                entries.append(TraceEntry.model_validate_json(path.read_text()))
            except Exception:
                continue  # skip corrupt trace files
        return entries

    def list_runs(self) -> list[str]:
        """List run ids that have traces on disk."""
        run_ids: set[str] = set()
        for path in self.trace_dir.glob("*.json"):
            parts = path.stem.split("_")
            if parts:
                run_ids.add(parts[0])
        return sorted(run_ids)

    def summary(self, run_id: str) -> dict[str, Any]:
        entries = self.query(run_id=run_id)
        total_cost = sum(e.cost for e in entries)
        total_tokens_in = sum(e.tokens_in for e in entries)
        total_tokens_out = sum(e.tokens_out for e in entries)
        steps = {}
        for e in entries:
            steps.setdefault(e.step, 0)
            steps[e.step] += 1
        return {
            "run_id": run_id,
            "total_entries": len(entries),
            "total_cost": total_cost,
            "total_tokens_in": total_tokens_in,
            "total_tokens_out": total_tokens_out,
            "steps": steps,
        }
