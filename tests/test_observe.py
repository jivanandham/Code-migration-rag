"""Tests for the observation layer."""
import pytest
from pathlib import Path
from migrator.graph.code_graph import CodeGraph
from migrator.observe.observer import MigrationObserver


def test_observe_diff(tmp_path):
    graph = CodeGraph()
    observer = MigrationObserver(
        graph=graph,
        source_language="python",
        target_language="typescript",
    )

    src = tmp_path / "foo.py"
    tgt = tmp_path / "foo.ts"
    src.write_text("def foo(): return 42")
    tgt.write_text("function foo() { return 42; }")

    mapping = observer.observe_diff(src, tgt, construct_kind="function")
    assert mapping.source_construct == "def foo(): return 42"
    assert mapping.target_construct == "function foo() { return 42; }"
    assert mapping.construct_kind == "function"

    # Should be recorded in the graph
    mappings = graph.all_mappings()
    assert len(mappings) == 1


def test_observe_directory(tmp_path):
    graph = CodeGraph()

    src_dir = tmp_path / "source"
    tgt_dir = tmp_path / "target"
    src_dir.mkdir()
    tgt_dir.mkdir()

    (src_dir / "helper.py").write_text("def helper(): return True")
    (tgt_dir / "helper.ts").write_text("function helper() { return true; }")

    observer = MigrationObserver(
        graph=graph,
        source_language="python",
        target_language="typescript",
    )
    mappings = observer.observe_directory(src_dir, tgt_dir)
    assert len(mappings) == 1
    assert mappings[0].construct_kind == "function"


def test_infer_kind():
    assert MigrationObserver._infer_kind("async def foo(): await bar()") == "async"
    assert MigrationObserver._infer_kind("class Foo: pass") == "class"
    assert MigrationObserver._infer_kind("def foo(): pass") == "function"
    assert MigrationObserver._infer_kind("import os") == "import"
