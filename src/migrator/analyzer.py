"""Code analyzer: extracts symbols and relations from source code to build
the code property graph.

Supports Python and TypeScript/JavaScript via tree-sitter when available,
falls back to regex-based extraction.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .contracts import GraphEdge, GraphNode, SymbolRef


class CodeAnalyzer:
    """Extracts symbols and relations from source files."""

    def __init__(self, language: str = "python") -> None:
        self.language = language.lower()

    def analyze_file(self, file_path: str | Path) -> tuple[list[SymbolRef], list[tuple[str, str, str]]]:
        """Returns (symbols, relations) where relations are (source_name, relation, target_name)."""
        p = Path(file_path)
        if not p.exists():
            return [], []
        content = p.read_text()
        if self.language == "python":
            return self._analyze_python(str(p), content)
        elif self.language in ("typescript", "javascript", "ts", "js"):
            return self._analyze_ts(str(p), content)
        else:
            return self._analyze_generic(str(p), content)

    def analyze_directory(self, dir_path: str | Path) -> tuple[list[SymbolRef], list[tuple[str, str, str]]]:
        """Recursively analyze all source files in a directory."""
        p = Path(dir_path)
        all_symbols: list[SymbolRef] = []
        all_relations: list[tuple[str, str, str]] = []

        extensions = self._extensions_for_language()
        for ext in extensions:
            for f in p.rglob(f"*{ext}"):
                if "node_modules" in str(f) or ".git" in str(f) or "__pycache__" in str(f):
                    continue
                symbols, relations = self.analyze_file(f)
                all_symbols.extend(symbols)
                all_relations.extend(relations)

        return all_symbols, all_relations

    def _extensions_for_language(self) -> list[str]:
        if self.language == "python":
            return [".py"]
        elif self.language in ("typescript", "ts"):
            return [".ts", ".tsx"]
        elif self.language in ("javascript", "js"):
            return [".js", ".jsx"]
        return [".py", ".ts", ".js"]

    def _analyze_python(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[tuple[str, str, str]]]:
        symbols: list[SymbolRef] = []
        relations: list[tuple[str, str, str]] = []

        # Extract imports
        for m in re.finditer(r'^(?:from\s+(\S+)\s+)?import\s+(.+)$', content, re.MULTILINE):
            module = m.group(1) or ""
            names = [n.strip().split(" as ")[0].strip() for n in m.group(2).split(",")]
            for name in names:
                sym = SymbolRef(
                    name=name,
                    kind="import",
                    file_path=file_path,
                    language="python",
                    qualified_name=f"{module}.{name}" if module else name,
                )
                symbols.append(sym)

        # Extract classes
        for m in re.finditer(r'^class\s+(\w+)(?:\(([^)]*)\))?:', content, re.MULTILINE):
            name = m.group(1)
            bases = m.group(2) or ""
            sym = SymbolRef(
                name=name,
                kind="class",
                file_path=file_path,
                language="python",
                qualified_name=name,
                signature=f"class {name}({bases})" if bases else f"class {name}",
            )
            symbols.append(sym)
            # Inheritance relations
            for base in [b.strip() for b in bases.split(",") if b.strip()]:
                relations.append((name, "depends_on", base))

        # Extract functions/methods
        for m in re.finditer(r'^(?:    )*(?:async\s+)?def\s+(\w+)\s*\(([^)]*)\)', content, re.MULTILINE):
            name = m.group(1)
            params = m.group(2)
            indent = len(m.group(0)) - len(m.group(0).lstrip())
            kind = "method" if indent > 0 else "function"
            if "async" in m.group(0):
                kind = "async"
            sym = SymbolRef(
                name=name,
                kind=kind,
                file_path=file_path,
                language="python",
                qualified_name=name,
                signature=f"def {name}({params})",
            )
            symbols.append(sym)

            # Extract function calls within the function body (rough)
            body_start = m.end()
            body_match = re.search(r'\n(?=\S)', content[body_start:])
            body_end = body_start + body_match.start() if body_match else len(content)
            body = content[body_start:body_end]
            for call_match in re.finditer(r'(\w+)\s*\(', body):
                callee = call_match.group(1)
                if callee not in ("if", "for", "while", "return", "print", "len", "range", "str", "int", "float", "bool", "list", "dict", "set", "tuple", "isinstance", "super"):
                    relations.append((name, "calls", callee))

        return symbols, relations

    def _analyze_ts(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[tuple[str, str, str]]]:
        symbols: list[SymbolRef] = []
        relations: list[tuple[str, str, str]] = []

        # Imports
        for m in re.finditer(r'import\s+(?:{([^}]+)}|(\w+))(?:\s+from)?\s+["\']([^"\']+)["\']', content):
            named = m.group(1)
            default = m.group(2)
            if named:
                for name in [n.strip().split(" as ")[0].strip() for n in named.split(",") if n.strip()]:
                    symbols.append(SymbolRef(
                        name=name, kind="import", file_path=file_path,
                        language="typescript", qualified_name=name,
                    ))
            if default:
                symbols.append(SymbolRef(
                    name=default, kind="import", file_path=file_path,
                    language="typescript", qualified_name=default,
                ))

        # Classes
        for m in re.finditer(r'(?:export\s+)?(?:abstract\s+)?class\s+(\w+)(?:\s+extends\s+(\w+))?(?:\s+implements\s+([\w,\s]+))?', content):
            name = m.group(1)
            symbols.append(SymbolRef(
                name=name, kind="class", file_path=file_path,
                language="typescript", qualified_name=name,
                signature=f"class {name}",
            ))
            if m.group(2):
                relations.append((name, "depends_on", m.group(2)))

        # Functions
        for m in re.finditer(r'(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\(([^)]*)\)', content):
            name = m.group(1)
            params = m.group(2)
            kind = "async" if "async" in m.group(0) else "function"
            symbols.append(SymbolRef(
                name=name, kind=kind, file_path=file_path,
                language="typescript", qualified_name=name,
                signature=f"function {name}({params})",
            ))

        # Arrow functions / methods
        for m in re.finditer(r'(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?\(([^)]*)\)\s*=>', content):
            name = m.group(1)
            kind = "async" if "async" in m.group(0) else "function"
            symbols.append(SymbolRef(
                name=name, kind=kind, file_path=file_path,
                language="typescript", qualified_name=name,
                signature=f"({m.group(2)}) =>",
            ))

        return symbols, relations

    def _analyze_generic(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[tuple[str, str, str]]]:
        # Fallback: just extract function-like patterns
        symbols: list[SymbolRef] = []
        for m in re.finditer(r'(?:function|def|func)\s+(\w+)\s*\(', content):
            symbols.append(SymbolRef(
                name=m.group(1), kind="function", file_path=file_path,
                qualified_name=m.group(1),
            ))
        return symbols, []
