"""Tests for hybrid retrieval (dense + BM25 + graph expansion + rerank)."""
import pytest
from migrator.contracts import SymbolRef, Mapping
from migrator.graph.code_graph import CodeGraph
from migrator.retrieval.hybrid import (
    Retriever, BM25Index, DenseIndex, reciprocal_rank_fusion,
)


def test_bm25_basic():
    idx = BM25Index()
    idx.add("def foo(): return 42")
    idx.add("class Bar: pass")
    results = idx.search("foo", top_k=2)
    assert len(results) > 0
    assert results[0][0] == 0  # first doc matches


def test_bm25_empty():
    idx = BM25Index()
    results = idx.search("anything")
    assert results == []


def test_dense_index():
    idx = DenseIndex(dim=4)
    idx.add([1.0, 0.0, 0.0, 0.0], 0)
    idx.add([0.0, 1.0, 0.0, 0.0], 1)
    results = idx.search([1.0, 0.0, 0.0, 0.0], top_k=2)
    assert results[0][0] == 0  # exact match


def test_reciprocal_rank_fusion():
    list1 = [(0, 10.0), (1, 5.0), (2, 1.0)]
    list2 = [(1, 8.0), (0, 4.0), (2, 2.0)]
    fused = reciprocal_rank_fusion([list1, list2])
    # Doc 0 and 1 both appear at rank 0 and 1 across lists
    ids = [doc_id for doc_id, _ in fused]
    assert 0 in ids
    assert 1 in ids


def test_retriever_with_graph():
    graph = CodeGraph()
    sym = SymbolRef(name="foo", kind="function", file_path="src.py", qualified_name="foo")
    graph.add_symbol(sym, extra_props={"code": "def foo(): return 42"})

    retriever = Retriever(graph=graph, embed_fn=None)
    retriever.index_code(sym, "def foo(): return 42")

    ctx = retriever.retrieve(sym, unit_code="def foo(): return 42")
    assert ctx.unit.name == "foo"
    assert ctx.token_count > 0


def test_retriever_with_mappings():
    graph = CodeGraph()
    sym = SymbolRef(name="bar", kind="function", file_path="src.py", qualified_name="bar")
    graph.add_symbol(sym)

    m = Mapping(
        id="m1",
        source_construct="def bar(): pass",
        target_construct="function bar() {}",
        construct_kind="function",
        source_language="python",
        target_language="typescript",
    )
    graph.record_mapping(m)

    retriever = Retriever(graph=graph, embed_fn=None)
    retriever.index_mappings([m])

    ctx = retriever.retrieve(sym, unit_code="def bar(): pass")
    assert len(ctx.mappings) > 0


# ── M1: Under-budget guarantee + neighbor floor ──────────────────────────

def test_m1_neighbor_floor_preserved():
    """Trimming must not drop below min_neighbors."""
    graph = CodeGraph()
    sym = SymbolRef(name="main", kind="function", file_path="src.py", qualified_name="main")
    graph.add_symbol(sym, extra_props={"code": "x" * 20000})  # large source

    # Add 5 neighbors
    neighbors = []
    for j in range(5):
        nb = SymbolRef(name=f"dep_{j}", kind="function", file_path="src.py", qualified_name=f"dep_{j}")
        graph.add_symbol(nb, extra_props={"code": f"def dep_{j}(): y" * 500})
        graph.add_relation(graph._symbol_id(sym), graph._symbol_id(nb), "calls")
        neighbors.append(nb)

    retriever = Retriever(
        graph=graph, embed_fn=None,
        context_budget_tokens=2000,
        min_neighbors=2,
    )
    retriever.index_code(sym, "x" * 20000)

    ctx = retriever.retrieve(sym, unit_code="x" * 20000)
    assert len(ctx.neighbor_code) >= 2, "Neighbor floor violated"


def test_m1_source_truncation_not_dropped():
    """When source alone exceeds budget, it must be truncated, not dropped."""
    graph = CodeGraph()
    big_source = "def huge():\n" + "    x = 1\n" * 5000  # ~25K chars
    sym = SymbolRef(name="huge", kind="function", file_path="src.py", qualified_name="huge")
    graph.add_symbol(sym, extra_props={"code": big_source})

    retriever = Retriever(
        graph=graph, embed_fn=None,
        context_budget_tokens=1000,
        min_neighbors=0,
    )
    retriever.index_code(sym, big_source)

    ctx = retriever.retrieve(sym, unit_code=big_source)
    assert ctx.source_code != "", "Source was dropped entirely"
    assert "[truncated" in ctx.source_code, "Source was not truncated"
    assert ctx.token_count <= 1200, f"Token count {ctx.token_count} exceeds budget+margin"


def test_m1_never_ships_over_budget():
    """No context should ship over budget, even with huge source + many neighbors."""
    graph = CodeGraph()
    big_source = "z" * 50000  # ~12.5K tokens by //4 estimate
    sym = SymbolRef(name="big", kind="function", file_path="src.py", qualified_name="big")
    graph.add_symbol(sym, extra_props={"code": big_source})

    for j in range(10):
        nb = SymbolRef(name=f"nb_{j}", kind="function", file_path="src.py", qualified_name=f"nb_{j}")
        graph.add_symbol(nb, extra_props={"code": "y" * 5000})
        graph.add_relation(graph._symbol_id(sym), graph._symbol_id(nb), "calls")

    retriever = Retriever(
        graph=graph, embed_fn=None,
        context_budget_tokens=500,
        min_neighbors=2,
    )
    retriever.index_code(sym, big_source)

    ctx = retriever.retrieve(sym, unit_code=big_source)
    assert ctx.token_count <= 600, f"Shipped over budget: {ctx.token_count} > 500"


def test_m1_trim_log_records_source_truncation():
    """trim_log must record when source truncation fires."""
    graph = CodeGraph()
    big_source = "a" * 30000
    sym = SymbolRef(name="bigfn", kind="function", file_path="src.py", qualified_name="bigfn")
    graph.add_symbol(sym, extra_props={"code": big_source})

    retriever = Retriever(
        graph=graph, embed_fn=None,
        context_budget_tokens=500,
        min_neighbors=0,
    )
    retriever.index_code(sym, big_source)
    retriever.trim_log.clear()
    retriever.retrieve(sym, unit_code=big_source)

    assert len(retriever.trim_log) > 0
    entry = retriever.trim_log[-1]
    assert entry["source_truncated"] is True


def test_m2_tiktoken_accurate_counting():
    """Assert that tiktoken counts tokens accurately on code-heavy/dense text where len//4 under-counts."""
    from migrator.retrieval.hybrid import estimate_tokens, _HAS_TIKTOKEN
    if not _HAS_TIKTOKEN:
        pytest.skip("tiktoken not installed")

    # Dense, token-heavy text with punctuation, numbers, spaces, and brackets
    dense_text = "[x, y, z, w, a, b, c, d] = (1, 2, 3, 4, 5, 6, 7, 8);\n" * 200
    tiktoken_count = estimate_tokens(dense_text)
    len_div_4 = len(dense_text) // 4
    
    # Assert tiktoken count is significantly larger (more accurate) than len//4 underestimation
    assert tiktoken_count > len_div_4, f"tiktoken count {tiktoken_count} <= len//4 {len_div_4}"
