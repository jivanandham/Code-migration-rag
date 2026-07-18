"""Data contracts for the migration harness.

Every hand-off between agents carries an explicit, typed schema.
The Coder returns a PatchProposal, never free-form prose.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Core references ──────────────────────────────────────────────────────

class SymbolRef(BaseModel):
    """A reference to a code symbol in either source or target codebase."""
    name: str
    kind: str = Field(description="function | class | method | import | variable | module")
    file_path: str
    line_start: int | None = None
    line_end: int | None = None
    language: str = ""
    signature: str = ""
    qualified_name: str = ""


class Diff(BaseModel):
    """A single file change as a unified diff or full-file replacement."""
    file_path: str
    change_type: str = Field(description="create | modify | delete")
    content: str = Field(description="Full target file content (for create/modify) or empty (delete)")
    diff: str = Field(default="", description="Unified diff if available")


class MappingRef(BaseModel):
    """A reference to a translation-memory mapping that informed a proposal."""
    mapping_id: str
    source_construct: str
    target_construct: str
    similarity: float = 0.0


# ── Translation memory ───────────────────────────────────────────────────

class Mapping(BaseModel):
    """A learned source→target mapping stored in the translation memory."""
    id: str
    source_construct: str = Field(description="Description or code of the source pattern")
    target_construct: str = Field(description="Description or code of the target pattern")
    source_symbol: SymbolRef | None = None
    target_symbol: SymbolRef | None = None
    construct_kind: str = Field(description="import | signature | class | function | async | error-handling | lifecycle | boilerplate | idiomatic")
    source_language: str = ""
    target_language: str = ""
    rationale: str = ""
    accepted: bool = True
    created_at: datetime = Field(default_factory=datetime.now)
    embedding: list[float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, description="Laplace-smoothed success rate")
    use_count: int = 0
    success_count: int = 0
    superseded_by: str | None = Field(default=None, description="ID of a newer conflicting mapping")


# ── Retrieval ────────────────────────────────────────────────────────────

class RetrievedContext(BaseModel):
    """The context bundle passed to the Coder for a single unit."""
    unit: SymbolRef
    source_code: str = ""
    neighbors: list[SymbolRef] = Field(default_factory=list)
    neighbor_code: list[str] = Field(default_factory=list)
    mappings: list[Mapping] = Field(default_factory=list)
    graph_relations: list[dict[str, str]] = Field(default_factory=list)
    retrieval_scores: dict[str, float] = Field(default_factory=dict)
    token_count: int = 0


# ── Proposals and verification ───────────────────────────────────────────

class PatchProposal(BaseModel):
    """The Coder's output — a typed, validated migration proposal."""
    unit: SymbolRef
    files_changed: list[Diff] = Field(default_factory=list)
    mappings_used: list[MappingRef] = Field(default_factory=list)
    rationale: str = ""
    high_risk: bool = False
    risk_reasons: list[str] = Field(default_factory=list)
    model_used: str = ""
    prompt_version: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    from_cache: bool = False


class TestStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    SKIP = "skip"


class TestResult(BaseModel):
    """A single test case result."""
    name: str
    status: TestStatus
    message: str = ""
    duration_ms: float = 0.0


class TestReport(BaseModel):
    """Machine-readable test output — the ground truth for the loop."""
    passed: bool
    verified: bool = Field(default=False, description="True only if at least one real check executed")
    compile_ok: bool = False
    typecheck_ok: bool = False
    tests: list[TestResult] = Field(default_factory=list)
    passed_count: int = 0
    failed_count: int = 0
    error_count: int = 0
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    sandbox_id: str = ""


# ── Workflow state ───────────────────────────────────────────────────────

class UnitStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    MIGRATED = "migrated"
    FAILED = "failed"
    ESCALATED = "escalated"
    APPROVED = "approved"
    MERGED = "merged"


class UnitState(BaseModel):
    """Per-unit workflow state (low-latency store)."""
    unit: SymbolRef
    status: UnitStatus = UnitStatus.PENDING
    retry_count: int = 0
    last_proposal: PatchProposal | None = None
    last_test_report: TestReport | None = None
    confirmation_status: str = ""  # "pending" | "approved" | "rejected"
    cost_incurred: float = 0.0
    models_used: list[str] = Field(default_factory=list)


class MigrationState(BaseModel):
    """Global workflow state for a migration run."""
    run_id: str
    source_language: str
    target_language: str
    units: list[UnitState] = Field(default_factory=list)
    migrated_units: set[str] = Field(default_factory=set)
    total_cost: float = 0.0
    started_at: datetime = Field(default_factory=datetime.now)
    completed_at: datetime | None = None


# ── Graph entities ───────────────────────────────────────────────────────

class GraphNode(BaseModel):
    """A node in the code property graph."""
    id: str
    label: str = Field(description="File | Class | Function | Method | Import | Variable | Config | Mapping")
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """An edge in the code property graph."""
    source: str
    target: str
    relation: str = Field(description="calls | imports | depends_on | defines | equivalent_to | maps_to")
    properties: dict[str, Any] = Field(default_factory=dict)


# ── Observability ────────────────────────────────────────────────────────

class TraceEntry(BaseModel):
    """A single trace event for observability."""
    run_id: str
    unit_id: str
    step: str = Field(description="retrieve | translate | verify | review | record | escalate")
    timestamp: datetime = Field(default_factory=datetime.now)
    model: str = ""
    prompt_version: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    retries: int = 0
    tools_called: list[str] = Field(default_factory=list)
    result_summary: str = ""
    test_report: TestReport | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
