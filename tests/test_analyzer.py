"""Tests for the code analyzer."""
import pytest
from pathlib import Path
from migrator.analyzer import CodeAnalyzer


def test_analyze_python_functions():
    code = """
def foo(a, b):
    return a + b

def bar():
    foo(1, 2)
"""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        analyzer = CodeAnalyzer(language="python")
        symbols, relations = analyzer.analyze_file(f.name)
        os.unlink(f.name)

    names = [s.name for s in symbols]
    assert "foo" in names
    assert "bar" in names
    # bar calls foo
    assert ("bar", "calls", "foo") in relations


def test_analyze_python_classes():
    code = """
class Animal:
    def speak(self):
        return ""

class Dog(Animal):
    def speak(self):
        return "woof"
"""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        analyzer = CodeAnalyzer(language="python")
        symbols, relations = analyzer.analyze_file(f.name)
        os.unlink(f.name)

    names = [s.name for s in symbols]
    assert "Animal" in names
    assert "Dog" in names
    assert ("Dog", "depends_on", "Animal") in relations


def test_analyze_python_imports():
    code = "import os\nfrom typing import List, Dict\n"
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        f.flush()
        analyzer = CodeAnalyzer(language="python")
        symbols, relations = analyzer.analyze_file(f.name)
        os.unlink(f.name)

    kinds = [s.kind for s in symbols]
    assert kinds.count("import") == 3  # os, List, Dict


def test_analyze_typescript():
    code = """
export function greet(name: string): string {
    return "hello";
}

class Foo extends Bar {
    constructor() { super(); }
}
"""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".ts", delete=False) as f:
        f.write(code)
        f.flush()
        analyzer = CodeAnalyzer(language="typescript")
        symbols, relations = analyzer.analyze_file(f.name)
        os.unlink(f.name)

    names = [s.name for s in symbols]
    assert "greet" in names
    assert "Foo" in names
    assert ("Foo", "depends_on", "Bar") in relations
