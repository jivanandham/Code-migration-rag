"""Tests for the tool contracts layer."""
from pathlib import Path

import pytest
from migrator.tools.contracts import (
    read_file, write_target_file, open_pull_request, HighRiskTool,
)
from migrator.contracts import SymbolRef, Mapping
from migrator.graph.code_graph import CodeGraph
from migrator.tools.contracts import get_neighbors, retrieve_mappings


def test_read_file(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("hello world")
    assert read_file(str(f)) == "hello world"


def test_read_file_nonexistent():
    assert read_file("/nonexistent/path/file.txt") == ""


def test_write_target_file_requires_confirmation(tmp_path):
    path = str(tmp_path / "out.ts")
    with pytest.raises(PermissionError, match="confirmation"):
        write_target_file(path, "content")


def test_write_target_file_with_confirmation(tmp_path):
    path = str(tmp_path / "out.ts")
    result = write_target_file(path, "content", confirmation_token="approved")
    assert result["bytes_written"] == len("content")
    assert Path(path).read_text() == "content"


def test_open_pull_request_requires_confirmation():
    with pytest.raises(PermissionError):
        open_pull_request("main", [])


def test_open_pull_request_with_confirmation():
    result = open_pull_request("feature", [{"file": "a.ts"}], confirmation_token="ok")
    assert result["branch"] == "feature"
    assert result["files_changed"] == 1


def test_get_neighbors():
    graph = CodeGraph()
    a = SymbolRef(name="a", kind="function", file_path="a.py", qualified_name="a")
    b = SymbolRef(name="b", kind="function", file_path="b.py", qualified_name="b")
    graph.add_symbol(a)
    graph.add_symbol(b)
    graph.add_relation(a, b, "calls")

    neighbors = get_neighbors(graph, a)
    assert len(neighbors) == 1
    assert neighbors[0]["name"] == "b"


def test_retrieve_mappings():
    graph = CodeGraph()
    m = Mapping(
        id="m1",
        source_construct="def foo(): pass",
        target_construct="function foo() {}",
        construct_kind="function",
        source_language="python",
        target_language="typescript",
    )
    graph.record_mapping(m)
    mappings = retrieve_mappings(graph, construct_kind="function")
    assert len(mappings) == 1
