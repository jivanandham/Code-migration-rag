"""Code analyzer: extracts symbols and relations from source code to build
the code property graph.

Python is parsed with `ast` (falling back to regexes for files that do not
parse, e.g. Python 2). TypeScript/JavaScript use regexes plus brace matching. Every other language is
split with tree-sitter where that is safe, and otherwise kept as whole files.

Every symbol carries its full source in `code`. Top-level code that belongs to
no function or class becomes one `module` symbol, so nothing in a file is
silently left out of a migration.
"""
from __future__ import annotations

import ast
import builtins
import re
import textwrap
from pathlib import Path

from .contracts import SymbolRef
from .languages import get_language

Relation = tuple[str, str, str]

MODULE_UNIT = "__module__"

_SKIP_DIRS = {"node_modules", ".git", "__pycache__", ".venv", "venv"}
_BUILTINS = set(dir(builtins))
_TS_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "return", "function", "super",
    "constructor", "typeof", "await", "new", "import", "require",
}


class CodeAnalyzer:
    """Extracts symbols and relations from source files."""

    def __init__(self, language: str = "python") -> None:
        self.spec = get_language(language)
        self.language = self.spec.name
        # Import statements of each analyzed file, by file path
        self.file_imports: dict[str, str] = {}

    def analyze_file(self, file_path: str | Path) -> tuple[list[SymbolRef], list[Relation]]:
        """Returns (symbols, relations) where relations are (source_name, relation, target_name)."""
        p = Path(file_path)
        if not p.exists():
            return [], []
        symbols, relations = self._analyze_content(str(p), read_source(p))
        if self.language not in ("python", "typescript", "javascript"):
            relations = self._word_relations(symbols)
        return symbols, relations

    def analyze_directory(self, dir_path: str | Path) -> tuple[list[SymbolRef], list[Relation]]:
        """Recursively analyze all source files in a directory.

        File paths are relative to `dir_path`, qualified names are unique across
        the directory (`pkg.module.Name`), and relations use qualified names
        wherever the target is defined in the directory."""
        root = Path(dir_path)
        all_symbols: list[SymbolRef] = []
        raw_relations: list[tuple[str, Relation]] = []
        seen: set[str] = set()

        for f in self.source_files(root):
            rel = f.relative_to(root)
            module = _module_name(rel)
            symbols, relations = self._analyze_content(rel.as_posix(), read_source(f))
            for sym in symbols:
                if sym.kind != "import":
                    name = f"{module}.{sym.qualified_name}" if module else sym.qualified_name
                    if name in seen:  # e.g. redefinition, or foo.ts next to foo.tsx
                        name = f"{name}@{rel.suffix.lstrip('.')}{sym.line_start}"
                    seen.add(name)
                    sym.qualified_name = name
            all_symbols.extend(symbols)
            raw_relations.extend((module, r) for r in relations)

        if self.language not in ("python", "typescript", "javascript"):
            return all_symbols, self._word_relations(all_symbols)
        return all_symbols, _resolve_relations(all_symbols, raw_relations)

    def source_files(self, root: Path) -> list[Path]:
        """Files of this language under `root`. Extensions match in any case,
        because old systems often produced names like PAYROLL.CBL."""
        extensions = {e.lower() for e in self.spec.extensions}
        return sorted(
            f for f in root.rglob("*")
            if f.suffix.lower() in extensions and f.is_file()
            and not _SKIP_DIRS & set(f.relative_to(root).parts)
        )

    @staticmethod
    def migration_units(symbols: list[SymbolRef]) -> list[SymbolRef]:
        """The symbols that are migrated on their own. Methods travel with
        their class, and imports are context rather than work."""
        return [s for s in symbols if s.kind != "import" and not s.parent]

    def _analyze_content(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[Relation]]:
        if self.language == "python":
            try:
                tree = ast.parse(content)
            except (SyntaxError, ValueError):
                return self._analyze_python_regex(file_path, content)
            return self._analyze_python(file_path, content, tree)
        if self.language in ("typescript", "javascript"):
            return self._analyze_ts(file_path, content)
        return self._analyze_other(file_path, content)

    # ── Python ──────────────────────────────────────────────────────

    def _analyze_python(
        self, file_path: str, content: str, tree: ast.Module,
    ) -> tuple[list[SymbolRef], list[Relation]]:
        lines = content.splitlines()
        symbols: list[SymbolRef] = []
        relations: list[Relation] = []

        def source_of(node: ast.stmt) -> tuple[str, int, int]:
            start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
            end = node.end_lineno or node.lineno
            return textwrap.dedent("\n".join(lines[start - 1:end])), start, end

        def add_function(node: ast.FunctionDef | ast.AsyncFunctionDef, parent: str = "") -> None:
            code, start, end = source_of(node)
            kind = "async" if isinstance(node, ast.AsyncFunctionDef) else ("method" if parent else "function")
            symbols.append(SymbolRef(
                name=node.name, kind=kind, file_path=file_path, language="python",
                line_start=start, line_end=end, parent=parent, code=code,
                qualified_name=f"{parent}.{node.name}" if parent else node.name,
                signature=f"def {node.name}({ast.unparse(node.args)})",
            ))

        aliases: dict[str, str] = {}      # local name -> dotted import path
        import_lines: list[str] = []
        defined: set[str] = set()         # functions and classes in this file
        assigned: set[str] = set()        # names bound by other top-level code
        definitions: list[ast.stmt] = []
        leftovers: list[ast.stmt] = []

        for i, node in enumerate(tree.body):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                import_lines.append(source_of(node)[0])
                module = (node.module or "") if isinstance(node, ast.ImportFrom) else ""
                for a in node.names:
                    dotted = f"{module}.{a.name}" if module else a.name
                    aliases[a.asname or a.name] = dotted
                    symbols.append(SymbolRef(
                        name=a.name, kind="import", file_path=file_path,
                        language="python", qualified_name=dotted, line_start=node.lineno,
                    ))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add_function(node)
                defined.add(node.name)
                definitions.append(node)
            elif isinstance(node, ast.ClassDef):
                code, start, end = source_of(node)
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                symbols.append(SymbolRef(
                    name=node.name, kind="class", file_path=file_path, language="python",
                    qualified_name=node.name, line_start=start, line_end=end, code=code,
                    signature=f"class {node.name}({bases})" if bases else f"class {node.name}",
                ))
                for child in node.body:
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        add_function(child, parent=node.name)
                defined.add(node.name)
                definitions.append(node)
            elif i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue  # module docstring
            else:
                names = {
                    n.id for n in ast.walk(node)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                } | {
                    n.name for n in ast.walk(node)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                }
                if names == {"__all__"}:
                    continue
                assigned |= names
                leftovers.append(node)

        self.file_imports[file_path] = "\n".join(import_lines)

        def dotted(node: ast.expr) -> str:
            """Name a referenced symbol, following this file's imports."""
            if isinstance(node, ast.Name):
                if node.id in defined:
                    return node.id
                if node.id in assigned:
                    return MODULE_UNIT
                return aliases.get(node.id, node.id)
            if isinstance(node, ast.Attribute):
                base = ast.unparse(node.value)
                if base in aliases:
                    return f"{aliases[base]}.{node.attr}"
            return ""

        def relate(source: str, nodes: list[ast.stmt]) -> None:
            for root in nodes:
                for base in getattr(root, "bases", []):
                    if target := dotted(base):
                        relations.append((source, "depends_on", target))
                for n in ast.walk(root):
                    if isinstance(n, ast.Call):
                        target = dotted(n.func)
                        if target and target not in _BUILTINS:
                            relations.append((source, "calls", target))
                    elif isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load):
                        target = dotted(n)
                        known = isinstance(n, ast.Attribute) or (
                            n.id in defined or n.id in assigned or n.id in aliases
                        )
                        if target and known:
                            relations.append((source, "depends_on", target))

        for node in definitions:
            relate(node.name, [node])  # type: ignore[attr-defined]

        # A file with nothing but imports (a re-exporting __init__.py) still
        # has to be migrated; its imports are its content.
        code = "\n".join(source_of(n)[0] for n in leftovers)
        if not code and not defined:
            code = self.file_imports[file_path]
        if code:
            symbols.append(_module_symbol(file_path, "python", code))
            relate(MODULE_UNIT, leftovers)

        return symbols, _dedupe(relations)

    def _analyze_python_regex(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[Relation]]:
        """Fallback for files the running Python cannot parse."""
        lines = content.splitlines()
        symbols: list[SymbolRef] = []
        relations: list[Relation] = []
        import_lines: list[str] = []
        leftovers: list[str] = []

        i = 0
        while i < len(lines):
            line = lines[i]
            if re.match(r"(?:from\s+\S+\s+)?import\s", line):
                import_lines.append(line)
                i += 1
                continue
            j = i
            while j < len(lines) and lines[j].startswith("@"):
                j += 1
            m = re.match(r"(async\s+)?(def|class)\s+(\w+)\s*(.*)", lines[j]) if j < len(lines) else None
            if not m:
                if line.strip() and not line.lstrip().startswith("#"):
                    leftovers.append(line)
                i += 1
                continue
            end = j + 1
            while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t)#"):
                end += 1
            code = "\n".join(lines[i:end]).rstrip()
            kind = "class" if m.group(2) == "class" else ("async" if m.group(1) else "function")
            symbols.append(SymbolRef(
                name=m.group(3), kind=kind, file_path=file_path, language="python",
                qualified_name=m.group(3), line_start=i + 1, line_end=end, code=code,
                signature=f"{m.group(2)} {m.group(3)}{m.group(4)}".rstrip(": "),
            ))
            i = end

        self.file_imports[file_path] = "\n".join(import_lines)
        if leftovers:
            symbols.append(_module_symbol(file_path, "python", "\n".join(leftovers)))
        names = {s.name for s in symbols}
        for s in symbols:
            for callee in re.findall(r"\b(\w+)\s*\(", s.code):
                if callee in names and callee != s.name:
                    relations.append((s.name, "calls", callee))
        return symbols, _dedupe(relations)

    # ── TypeScript / JavaScript ─────────────────────────────────────

    def _analyze_ts(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[Relation]]:
        symbols: list[SymbolRef] = []
        relations: list[Relation] = []
        aliases: dict[str, str] = {}
        spans: list[tuple[int, int]] = []  # text covered by imports and symbols

        import_re = r'^[ \t]*import\s+(?:type\s+)?(?:([^"\';]*?)\s+from\s+)?["\']([^"\']+)["\'];?'
        import_lines: list[str] = []
        for m in re.finditer(import_re, content, re.MULTILINE):
            spans.append(m.span())
            import_lines.append(m.group(0).strip())
            clause, module = m.group(1) or "", m.group(2)
            braces = re.search(r"{([^}]*)}", clause)
            names = [n.strip() for n in braces.group(1).split(",") if n.strip()] if braces else []
            default = re.sub(r"{[^}]*}", "", clause).strip(" ,\n")
            if default:
                names.append(default)
            for name in names:
                original, _, alias = name.removeprefix("type ").partition(" as ")
                original = original.strip()
                aliases[alias.strip() or original] = f"{module.strip('./').replace('/', '.')}.{original}"
                symbols.append(SymbolRef(
                    name=alias.strip() if original == "*" else original, kind="import",
                    file_path=file_path, language="typescript", qualified_name=original,
                ))
        self.file_imports[file_path] = "\n".join(import_lines)

        prefix = r"^[ \t]*(?:export\s+)?(?:default\s+)?"
        found: list[tuple[int, int, SymbolRef, str]] = []

        def add(m: re.Match, name: str, kind: str, signature: str, base: str = "") -> None:
            end = _ts_end(content, m.end())
            found.append((m.start(), end, SymbolRef(
                name=name, kind=kind, file_path=file_path, language="typescript",
                qualified_name=name, signature=signature,
                line_start=content.count("\n", 0, m.start()) + 1,
                line_end=content.count("\n", 0, end) + 1,
                code=content[m.start():end].strip(),
            ), base))

        for m in re.finditer(prefix + r"(?:abstract\s+)?class\s+(\w+)(?:<[^{]*?>)?(?:\s+extends\s+([\w.]+))?", content, re.MULTILINE):
            add(m, m.group(1), "class", f"class {m.group(1)}", m.group(2) or "")
        for m in re.finditer(prefix + r"(async\s+)?function\s*\*?\s*(\w+)\s*(?:<[^(]*>)?\(([^)]*)\)", content, re.MULTILINE):
            add(m, m.group(2), "async" if m.group(1) else "function", f"function {m.group(2)}({m.group(3)})")
        for m in re.finditer(prefix + r"(?:const|let|var)\s+(\w+)(?:\s*:[^=]+)?\s*=\s*(async\s+)?\(([^)]*)\)(?:\s*:[^=]+)?\s*=>", content, re.MULTILINE):
            add(m, m.group(1), "async" if m.group(2) else "function", f"({m.group(3)}) =>")

        found.sort(key=lambda f: (f[0], -f[1]))
        top: list[tuple[int, int, SymbolRef, str]] = []
        for item in found:
            enclosing = top[-1] if top and item[0] < top[-1][1] else None
            if enclosing:
                item[2].parent = enclosing[2].name
                item[2].qualified_name = f"{enclosing[2].name}.{item[2].name}"
            else:
                top.append(item)
                spans.append(item[:2])
            symbols.append(item[2])

        names = {t[2].name for t in top}
        leftover = _outside(content, spans)
        if re.sub(r"//[^\n]*|/\*.*?\*/|\"use strict\"|'use strict'|[\s;]", "", leftover, flags=re.S):
            symbols.append(_module_symbol(file_path, "typescript", leftover.strip()))
            assigned = set(re.findall(r"^\s*(?:export\s+)?(?:const|let|var|type|interface|enum)\s+(\w+)", leftover, re.M))
        else:
            assigned = set()

        for sym, base in [(t[2], t[3]) for t in top] + [(s, "") for s in symbols if s.kind == "module"]:
            if base:
                relations.append((sym.name, "depends_on", aliases.get(base, base)))
            body = sym.code[sym.code.find("{") + 1:] if sym.kind != "module" else sym.code
            for callee in re.findall(r"(?<![.\w])(\w+)\s*\(", body):
                if callee not in _TS_KEYWORDS and callee != sym.name:
                    relations.append((sym.name, "calls", aliases.get(callee, callee)))
            for word in set(re.findall(r"(?<![.\w])[A-Za-z_]\w*", body)):
                if word in aliases or (word in names and word != sym.name):
                    relations.append((sym.name, "depends_on", aliases.get(word, word)))
                elif word in assigned and sym.kind != "module":
                    relations.append((sym.name, "depends_on", MODULE_UNIT))

        return symbols, _dedupe(relations)

    # ── Every other language ────────────────────────────────────────

    def _analyze_other(self, file_path: str, content: str) -> tuple[list[SymbolRef], list[Relation]]:
        """Split a file with tree-sitter where that is safe; otherwise the whole
        file is one unit, which is always correct, only coarser."""
        lang = self.spec.name
        split = _split_top_level(content, self.spec.grammar) if self.spec.grammar else None
        if split is None:
            self.file_imports[file_path] = ""
            if not content.strip():
                return [], []
            unit = _module_symbol(file_path, lang, content)
            unit.name = Path(file_path).stem
            unit.signature = f"file {file_path}"
            return [unit], []

        definitions, imports, leftover = split
        self.file_imports[file_path] = imports
        symbols = [
            SymbolRef(
                name=name, kind=kind, file_path=file_path, language=lang, qualified_name=name,
                signature=code.split("\n", 1)[0].strip(), line_start=start, line_end=end, code=code,
            )
            for name, kind, code, start, end in definitions
        ]
        if leftover.strip():
            symbols.append(_module_symbol(file_path, lang, leftover))
        return symbols, []

    def _word_relations(self, units: list[SymbolRef]) -> list[Relation]:
        """Relations by mentioned name: a unit depends on the units it names,
        first in its own file, then on a name that is unique in the codebase.
        This covers calls as well as COPY, CALL 'PROG', #include and the like."""
        def norm(word: str) -> str:
            return word.lower() if self.spec.case_insensitive else word

        in_file: dict[tuple[str, str], str] = {}
        anywhere: dict[str, set[str]] = {}
        for u in units:
            names = {norm(u.name)}
            if u.kind == "module":
                names = {norm(Path(u.file_path).stem)}
            for name in names:
                in_file[(u.file_path, name)] = u.qualified_name
                anywhere.setdefault(name, set()).add(u.qualified_name)

        relations: list[Relation] = []
        modules = {u.file_path: u for u in units if u.kind == "module" and u.name == MODULE_UNIT}
        for u in units:
            text = norm(u.code + "\n" + self.file_imports.get(u.file_path, ""))
            words = set(re.findall(r"\w+", text)) | set(re.findall(r"[\w$#@-]+", text))
            for word in words:
                if len(word) < 3:
                    continue
                target = in_file.get((u.file_path, word))
                if target is None and len(anywhere.get(word, ())) == 1:
                    target = next(iter(anywhere[word]))
                if target:
                    relations.append((u.qualified_name, "depends_on", target))
        # Units rely on their file's remaining code (types, constants), unless
        # that code is a script which itself uses them
        users = {(s, t) for s, _, t in relations}
        for u in units:
            module = modules.get(u.file_path)
            if module and module is not u and (module.qualified_name, u.qualified_name) not in users:
                relations.append((u.qualified_name, "depends_on", module.qualified_name))
        return _dedupe(sorted(relations))


# ── Helpers ─────────────────────────────────────────────────────────────

def read_source(path: Path) -> str:
    """Read source text. Old code is often not UTF-8."""
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = data.decode("latin-1")  # accepts any byte
    return text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\x1a")  # DOS end-of-file mark


_IMPORT_NODE = re.compile(r"import|include|^using_|^use_|^package_(clause|declaration|header|identifier)|^namespace_use|^extern_crate")
_DEFINITION_NODE = re.compile(
    r"func|method|class|struct|enum|trait|impl|interface|module|mod_item|subroutine|procedure|record"
    r"|object|protocol|extension|mixin|type_(declaration|definition|item|alias)|^program$|macro_definition|constructor"
)
_NOT_A_DEFINITION = re.compile(r"call|expression|invocation|preproc")


def _split_top_level(
    content: str, grammar: str,
) -> tuple[list[tuple[str, str, str, int, int]], str, str] | None:
    """(definitions, imports, everything else), or None if the file should
    stay whole: no usable grammar, a file it cannot fully parse, or nothing
    to split."""
    try:
        from tree_sitter_language_pack import get_parser
        parser = get_parser(grammar)  # type: ignore[arg-type]
    except (ImportError, LookupError, ValueError):
        return None
    data = content.encode("utf-8")
    root = parser.parse(data).root_node
    if root.has_error:
        return None

    definitions: list[tuple[str, str, str, int, int]] = []
    imports: list[str] = []
    leftover: list[str] = []
    pos = 0            # everything before this byte is accounted for
    pending = 0        # start of comments and attributes that belong to the next node
    for node in root.children:
        if node.start_byte < pos:
            continue
        # Annotations like #[derive] or doc comments travel with what follows
        if re.search(r"comment|^attribute_item|^attribute_list|^annotation|^decorator", node.type):
            continue
        end = node.end_byte
        text = data[pending:end].decode("utf-8")
        name = "" if _NOT_A_DEFINITION.search(node.type) else _definition_name(node)
        if _IMPORT_NODE.search(node.type):
            imports.append(text.strip())
        elif name and _DEFINITION_NODE.search(_effective_type(node)):
            definitions.append((
                name, _kind_of(_effective_type(node)), text.strip("\n"),
                data.count(b"\n", 0, pending) + 1, node.end_point[0] + 1,
            ))
        else:
            leftover.append(text)
        pos = pending = end
    tail = data[pending:].decode("utf-8")
    if not definitions:
        return None
    if tail.strip():
        leftover.append(tail)
    rest = "".join(leftover)
    return definitions, "\n".join(imports), rest if re.search(r"\w", rest) else ""


def _effective_type(node) -> str:
    """See through wrappers such as `export`, templates and decorators."""
    if re.search(r"template_declaration|decorated|export", node.type):
        for child in node.named_children:
            if _DEFINITION_NODE.search(child.type):
                return child.type
    return node.type


def _definition_name(node) -> str:
    """The declared name: a `name` field, or the first identifier-like node on
    the way down through declarators and headers (never inside a body)."""
    queue = [node]
    while queue:
        current = queue.pop(0)
        named = current.child_by_field_name("name")
        if named is not None:
            return named.text.decode("utf-8")
        if current.child_count == 0 or current.type in ("name", "scoped_identifier", "qualified_identifier"):
            if re.search(r"identifier|^name$|constant", current.type):
                return current.text.decode("utf-8")
            continue
        body = current.child_by_field_name("body")
        kind = current.child_by_field_name("type")
        queue.extend(
            c for c in current.named_children
            if c != body and (c != kind or "impl" in current.type)
            and not re.search(r"body|block|parameter|modifier|comment|attribute|annotation", c.type)
        )
    return ""


def _kind_of(node_type: str) -> str:
    for word, kind in (
        ("method", "method"), ("func", "function"), ("subroutine", "function"), ("procedure", "function"),
        ("interface", "interface"), ("struct", "struct"), ("enum", "enum"), ("trait", "trait"),
        ("impl", "impl"), ("class", "class"), ("module", "class"), ("object", "class"), ("record", "class"),
    ):
        if word in node_type:
            return kind
    return "function" if "constructor" in node_type else "type"


def _module_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _module_symbol(file_path: str, language: str, code: str) -> SymbolRef:
    return SymbolRef(
        name=MODULE_UNIT, kind="module", file_path=file_path, language=language,
        qualified_name=MODULE_UNIT, code=code, line_start=1,
        signature=f"module-level code of {file_path}",
    )


def _dedupe(relations: list[Relation]) -> list[Relation]:
    """Drop repeats and self-references; a call outranks a plain reference."""
    calls = {(s, t) for s, r, t in relations if r == "calls"}
    return [
        (s, r, t) for s, r, t in dict.fromkeys(relations)
        if s != t and not (r == "depends_on" and (s, t) in calls)
    ]


def _resolve_relations(symbols: list[SymbolRef], relations: list[tuple[str, Relation]]) -> list[Relation]:
    """Rewrite relation ends as qualified names where the target is known."""
    units = CodeAnalyzer.migration_units(symbols)
    qualified = {u.qualified_name for u in units}
    by_name: dict[str, list[str]] = {}
    for u in units:
        by_name.setdefault(u.name, []).append(u.qualified_name)

    def resolve(module: str, name: str) -> str:
        local = f"{module}.{name}" if module else name
        if local in qualified:
            return local
        if name in qualified:
            return name
        # Imports may be written relative to a package inside the directory
        candidates = by_name.get(name.rpartition(".")[2], [])
        if "." in name:
            candidates = [c for c in candidates if c.endswith(f".{name}") or name.endswith(f".{c}")]
        return candidates[0] if len(candidates) == 1 else name

    return _dedupe([
        (f"{module}.{src}" if module else src, rel, resolve(module, tgt))
        for module, (src, rel, tgt) in relations
    ])


def _outside(content: str, spans: list[tuple[int, int]]) -> str:
    parts, pos = [], 0
    for start, end in sorted(spans):
        if start > pos:
            parts.append(content[pos:start])
        pos = max(pos, end)
    parts.append(content[pos:])
    return "\n".join(p.strip("\n") for p in parts if p.strip())


def _ts_end(content: str, pos: int) -> int:
    """End of a declaration: its matching brace, or the end of the expression
    for a brace-less arrow function. Skips strings and comments."""
    depth, opened, i = 0, False, pos
    while i < len(content):
        ch = content[i]
        if content.startswith("//", i):
            newline = content.find("\n", i)
            i = len(content) if newline < 0 else newline
            continue
        if content.startswith("/*", i):
            close = content.find("*/", i + 2)
            i = len(content) if close < 0 else close + 2
            continue
        if ch in "\"'`":
            i += 1
            while i < len(content) and content[i] != ch:
                i += 2 if content[i] == "\\" else 1
        elif ch in "{([":
            depth += 1
            opened = opened or ch == "{"
        elif ch in "})]":
            depth -= 1
            if depth <= 0 and opened and ch == "}":
                return i + 1
        elif ch == ";" and depth == 0:
            return i + 1
        i += 1
    return len(content)
