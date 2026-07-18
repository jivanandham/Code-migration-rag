"""Tests for the code property graph and translation memory."""
import pytest
from migrator.contracts import SymbolRef, Mapping
from migrator.graph.code_graph import CodeGraph, GraphNode, GraphEdge, InMemoryGraph


def test_add_and_find_symbol():
    g = CodeGraph()
    sym = SymbolRef(name="foo", kind="function", file_path="src.py", qualified_name="foo")
    node_id = g.add_symbol(sym)
    node = g.find_node(sym)
    assert node is not None
    assert node.properties["name"] == "foo"


def test_add_relation_and_neighbors():
    g = CodeGraph()
    a = SymbolRef(name="a", kind="function", file_path="a.py", qualified_name="a")
    b = SymbolRef(name="b", kind="function", file_path="b.py", qualified_name="b")
    g.add_symbol(a)
    g.add_symbol(b)
    g.add_relation(a, b, "calls")

    neighbors = g.get_neighbors(a, depth=1)
    assert len(neighbors) == 1
    assert neighbors[0].properties["name"] == "b"


def test_record_and_find_mapping():
    g = CodeGraph()
    m = Mapping(
        id="m1",
        source_construct="def foo(): pass",
        target_construct="function foo() {}",
        construct_kind="function",
        source_language="python",
        target_language="typescript",
    )
    g.record_mapping(m)
    found = g.find_mappings(construct_kind="function")
    assert len(found) == 1
    assert found[0].id == "m1"


def test_topological_sort_leaves_first():
    g = CodeGraph()
    a = SymbolRef(name="a", kind="function", file_path="a.py", qualified_name="a")
    b = SymbolRef(name="b", kind="function", file_path="b.py", qualified_name="b")
    c = SymbolRef(name="c", kind="function", file_path="c.py", qualified_name="c")
    g.add_symbol(a)
    g.add_symbol(b)
    g.add_symbol(c)
    # a calls b, b calls c → c should come first
    g.add_relation(a, b, "calls")
    g.add_relation(b, c, "calls")

    ordered = g.topological_sort([a, b, c])
    assert ordered[0].name == "c"  # leaf first
    assert ordered[-1].name == "a"


def test_in_memory_graph_cycle():
    g = InMemoryGraph()
    g.add_node(GraphNode(id="x", label="Function"))
    g.add_node(GraphNode(id="y", label="Function"))
    g.add_edge(GraphEdge(source="x", target="y", relation="calls"))
    g.add_edge(GraphEdge(source="y", target="x", relation="calls"))
    # Should not infinite loop
    result = g.topological_sort(["x", "y"])
    assert len(result) == 2


def test_make_mapping_id_deterministic():
    id1 = CodeGraph.make_mapping_id("a", "b")
    id2 = CodeGraph.make_mapping_id("a", "b")
    id3 = CodeGraph.make_mapping_id("a", "c")
    assert id1 == id2
    assert id1 != id3
