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
