"""Observation layer: watches human migrations and builds the knowledge graph
+ translation memory from what it sees.

This is the core mechanism: "creates graph based on action performed by you."
The observer records before/after diffs and the files you read, then builds
the code property graph with equivalent_to edges.
"""
from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from ..analyzer import CodeAnalyzer
from ..contracts import Mapping, SymbolRef
from ..graph.code_graph import CodeGraph
from ..llm.client import EmbeddingClient


class MigrationObserver:
    """Records human migrations and builds the graph + translation memory."""

    def __init__(
        self,
        graph: CodeGraph,
        source_language: str = "python",
        target_language: str = "typescript",
        embed_client: EmbeddingClient | None = None,
    ) -> None:
        self.graph = graph
        self.source_language = source_language
        self.target_language = target_language
        self.embed_client = embed_client
        self._source_analyzer = CodeAnalyzer(language=source_language)
        self._target_analyzer = CodeAnalyzer(language=target_language)
        self._recorded_mappings: list[Mapping] = []

    def observe_directory(self, source_dir: str | Path, target_dir: str | Path) -> list[Mapping]:
        """Compare source and target directories to infer migrations.

        Matches files by name and records before/after as mappings.
        Also builds the code property graph from both codebases.
        """
        source_path = Path(source_dir)
        target_path = Path(target_dir)

        # Build code property graph from source
        self._build_graph_from_dir(source_path, self._source_analyzer, self.source_language)

        # Record mappings by matching files
        mappings: list[Mapping] = []
        src_files = self._collect_source_files(source_path)
        tgt_files = self._collect_source_files(target_path, self._target_analyzer)

        # Match by filename (without extension)
        tgt_by_name: dict[str, Path] = {}
        for f in tgt_files:
            tgt_by_name[f.stem] = f

        for src_file in src_files:
            tgt_file = tgt_by_name.get(src_file.stem)
            if tgt_file:
                mapping = self._create_mapping_from_files(src_file, tgt_file)
                if mapping:
                    mappings.append(mapping)
                    self.graph.record_mapping(mapping)
                    self._recorded_mappings.append(mapping)

        return mappings

    def observe_diff(
        self,
        source_file: str | Path,
        target_file: str | Path,
        construct_kind: str = "function",
        rationale: str = "",
    ) -> Mapping:
        """Record a single file migration as a mapping."""
        src_path = Path(source_file)
        tgt_path = Path(target_file)
        source_code = src_path.read_text() if src_path.exists() else ""
        target_code = tgt_path.read_text() if tgt_path.exists() else ""

        mapping = Mapping(
            id=CodeGraph.make_mapping_id(source_code[:200], target_code[:200]),
            source_construct=source_code,
            target_construct=target_code,
            construct_kind=construct_kind,
            source_language=self.source_language,
            target_language=self.target_language,
            rationale=rationale,
            accepted=True,
        )
        if self.embed_client:
            text = f"{source_code}\n---\n{target_code}"
            mapping.embedding = self.embed_client.embed(text)

        self.graph.record_mapping(mapping)
        self._recorded_mappings.append(mapping)
        return mapping

    def recorded_mappings(self) -> list[Mapping]:
        return self._recorded_mappings

    def _build_graph_from_dir(self, dir_path: Path, analyzer: CodeAnalyzer, language: str) -> None:
        symbols, relations = analyzer.analyze_directory(dir_path)
        for sym in symbols:
            sym.language = language
            self.graph.add_symbol(sym, extra_props={"code": sym.signature})
        for src_name, relation, tgt_name in relations:
            # Find symbols by name
            src_nodes = [n for n in self.graph.all_nodes() if n.properties.get("name") == src_name]
            tgt_nodes = [n for n in self.graph.all_nodes() if n.properties.get("name") == tgt_name]
            if src_nodes and tgt_nodes:
                self.graph.add_relation(
                    src_nodes[0].id,
                    tgt_nodes[0].id,
                    relation,
                )

    def _collect_source_files(self, dir_path: Path, analyzer: CodeAnalyzer | None = None) -> list[Path]:
        a = analyzer or self._source_analyzer
        extensions = a._extensions_for_language()
        files: list[Path] = []
        for ext in extensions:
            for f in dir_path.rglob(f"*{ext}"):
                if "node_modules" in str(f) or ".git" in str(f) or "__pycache__" in str(f):
                    continue
                files.append(f)
        return files

    def _create_mapping_from_files(self, src_file: Path, tgt_file: Path) -> Mapping | None:
        source_code = src_file.read_text()
        target_code = tgt_file.read_text()
        if not source_code or not target_code:
            return None

        # Determine construct kind from file content
        kind = self._infer_kind(source_code)

        mapping = Mapping(
            id=CodeGraph.make_mapping_id(source_code[:200], target_code[:200]),
            source_construct=source_code,
            target_construct=target_code,
            construct_kind=kind,
            source_language=self.source_language,
            target_language=self.target_language,
            rationale=f"Migrated {src_file.name} to {tgt_file.name}",
            accepted=True,
        )
        if self.embed_client:
            text = f"{source_code}\n---\n{target_code}"
            mapping.embedding = self.embed_client.embed(text)

        return mapping

    @staticmethod
    def _infer_kind(code: str) -> str:
        if "async" in code or "await" in code:
            return "async"
        if "class " in code:
            return "class"
        if "def " in code or "function " in code:
            return "function"
        if "import " in code and len(code.split("\n")) < 5:
            return "import"
        return "idiomatic"
