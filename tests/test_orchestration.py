"""Tests for the orchestration graph."""
import pytest
from migrator.contracts import SymbolRef, PatchProposal, TestReport, TestStatus, TestResult
from migrator.graph.code_graph import CodeGraph
from migrator.agents.planner import Planner
from migrator.agents.retriever_agent import RetrieverAgent
from migrator.agents.coder import Coder
from migrator.agents.executor import Executor
from migrator.agents.reviewer import Reviewer
from migrator.gates import ApprovalGate, RiskAssessor
from migrator.state import StateStore
from migrator.observability import TraceLogger
from migrator.retrieval.hybrid import Retriever
from migrator.sandbox.verifier import SandboxVerifier
from migrator.config import SandboxConfig
from migrator.orchestration.graph import OrchestrationGraph


def test_planner_topological_sort():
    graph = CodeGraph()
    a = SymbolRef(name="a", kind="function", file_path="a.py", qualified_name="a")
    b = SymbolRef(name="b", kind="function", file_path="b.py", qualified_name="b")
    c = SymbolRef(name="c", kind="function", file_path="c.py", qualified_name="c")
    graph.add_symbol(a)
    graph.add_symbol(b)
    graph.add_symbol(c)
    graph.add_relation(a, b, "calls")
    graph.add_relation(b, c, "calls")

    planner = Planner(graph)
    ordered = planner.plan([a, b, c])
    assert ordered[0].name == "c"  # leaf first


def test_planner_classify_complexity():
    graph = CodeGraph()
    sym = SymbolRef(name="simple", kind="function", file_path="a.py", qualified_name="simple")
    graph.add_symbol(sym)
    planner = Planner(graph)
    assert planner.classify_complexity(sym) == "mechanical"


def test_planner_classify_idiomatic():
    graph = CodeGraph()
    sym = SymbolRef(name="complex", kind="function", file_path="a.py", qualified_name="complex")
    graph.add_symbol(sym)
    # Add many neighbors
    for i in range(7):
        n = SymbolRef(name=f"dep{i}", kind="function", file_path=f"d{i}.py", qualified_name=f"dep{i}")
        graph.add_symbol(n)
        graph.add_relation(sym, n, "calls")
    planner = Planner(graph)
    assert planner.classify_complexity(sym) == "idiomatic"


def test_orchestration_full_loop(tmp_path):
    """Test the full orchestration loop with a mock setup."""
    graph = CodeGraph()
    sym = SymbolRef(name="foo", kind="function", file_path="src.py", qualified_name="foo")
    graph.add_symbol(sym, extra_props={"code": "def foo(): return 42"})

    retriever = Retriever(graph=graph, embed_fn=None)
    retriever.index_code(sym, "def foo(): return 42")

    risk_assessor = RiskAssessor()
    gate = ApprovalGate(require_approval=False)
    state_store = StateStore()
    trace_logger = TraceLogger(trace_dir=str(tmp_path / "traces"), mask=True)
    sandbox = SandboxVerifier(SandboxConfig(mode="local"), target_dir=str(tmp_path / "sandbox"))

    # Mock LLM client
    class MockModel:
        model = "mock"
    class MockLLM:
        cheap = MockModel()
        strong = MockModel()
        def complete_json(self, messages, model_tier="cheap", max_retries=3):
            return {
                "files_changed": [{
                    "file_path": "out.ts",
                    "change_type": "create",
                    "content": "function foo() { return 42; }",
                }],
                "mappings_used": [],
                "rationale": "mechanical translation",
                "high_risk": False,
            }

    coder = Coder(MockLLM(), risk_assessor, "python", "typescript")
    planner = Planner(graph)
    retriever_agent = RetrieverAgent(retriever)
    executor = Executor(sandbox)
    reviewer = Reviewer(graph)

    orch = OrchestrationGraph(
        planner=planner,
        retriever=retriever_agent,
        coder=coder,
        executor=executor,
        reviewer=reviewer,
        gate=gate,
        state_store=state_store,
        trace_logger=trace_logger,
        max_retries=2,
        source_language="python",
        target_language="typescript",
    )

    state = orch.run([sym])
    assert len(state.units) == 1
    # Check that at least the retrieve step was traced
    traces = trace_logger.query(run_id=state.run_id, step="retrieve")
    assert len(traces) == 1


def test_orchestration_oversized_escalation(tmp_path):
    """Test that a unit whose source code alone exceeds budget is escalated early."""
    graph = CodeGraph()
    sym = SymbolRef(name="huge", kind="function", file_path="src.py", qualified_name="huge")
    # 8000 characters of 'x' -> ~2000 tokens
    graph.add_symbol(sym, extra_props={"code": "x" * 8000})

    # Set context budget to only 200 tokens
    retriever = Retriever(graph=graph, embed_fn=None, context_budget_tokens=200)
    retriever.index_code(sym, "x" * 8000)

    risk_assessor = RiskAssessor()
    gate = ApprovalGate(require_approval=False)
    state_store = StateStore()
    trace_logger = TraceLogger(trace_dir=str(tmp_path / "traces"), mask=True)

    class FailLLM:
        cheap = None
        strong = None
        def complete_json(self, messages, model_tier="cheap", max_retries=3):
            raise AssertionError("Model should NOT be called for oversized unit")

    # Always pass verification (won't be reached anyway)
    class PassVerifier:
        def apply(self, proposal): pass
        def run_tests(self):
            return TestReport(passed=True, compile_ok=True, typecheck_ok=True, verified=True)

    orch = OrchestrationGraph(
        planner=Planner(graph),
        retriever=RetrieverAgent(retriever),
        coder=Coder(FailLLM(), risk_assessor, "python", "typescript"),
        executor=Executor(PassVerifier()),
        reviewer=Reviewer(graph),
        gate=gate,
        state_store=state_store,
        trace_logger=trace_logger,
        max_retries=2,
        source_language="python",
        target_language="typescript",
    )

    state = orch.run([sym])
    # Verify the unit is marked escalated
    unit_state = state.units[0]
    from migrator.contracts import UnitStatus
    assert unit_state.status == UnitStatus.ESCALATED
    
    # Check trace log for escalation step
    escalations = trace_logger.query(run_id=state.run_id, step="escalate")
    assert len(escalations) == 1
    assert "Oversized unit" in escalations[0].result_summary
