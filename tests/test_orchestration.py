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
    sandbox = SandboxVerifier(SandboxConfig(), target_dir=str(tmp_path / "sandbox"))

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
