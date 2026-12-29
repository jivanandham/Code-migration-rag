"""Code property graph + translation memory.

Models the source codebase as entities and relations (code-property-graph),
plus an `equivalent_to` / `maps_to` mapping layer that accumulates learned
migrations. Uses Neo4j when available, falls back to an in-memory graph.
"""
from __future__ import annotations

import hashlib
import re
import threading
import uuid
from typing import Any

from ..contracts import GraphEdge, GraphNode, Mapping, SymbolRef


class InMemoryGraph:
    """Simple adjacency-list graph with node/edge properties.

    Thread-safe: all mutations are guarded by an RLock so concurrent unit
    migrations can record mappings and update confidence without corruption.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, GraphNode] = {}
        self._out_edges: dict[str, list[GraphEdge]] = {}
        self._in_edges: dict[str, list[GraphEdge]] = {}
        self._mappings: dict[str, Mapping] = {}
        self._mapping_by_key: dict[tuple[str, str, str], str] = {}  # (norm_source, src_lang, tgt_lang) -> mapping id
        self._lock = threading.RLock()

    # ── Nodes ───────────────────────────────────────────────────────

    def add_node(self, node: GraphNode) -> None:
        with self._lock:
            self._nodes[node.id] = node
            self._out_edges.setdefault(node.id, [])
            self._in_edges.setdefault(node.id, [])

    def get_node(self, node_id: str) -> GraphNode | None:
        return self._nodes.get(node_id)

    def find_nodes(self, label: str | None = None, **props) -> list[GraphNode]:
        results = []
        for n in self._nodes.values():
            if label and n.label != label:
                continue
            if all(n.properties.get(k) == v for k, v in props.items()):
                results.append(n)
        return results

    # ── Edges ───────────────────────────────────────────────────────

    def add_edge(self, edge: GraphEdge) -> None:
        with self._lock:
            self._out_edges.setdefault(edge.source, []).append(edge)
            self._in_edges.setdefault(edge.target, []).append(edge)

    def neighbors(self, node_id: str, relation: str | None = None, depth: int = 1) -> list[GraphNode]:
        visited: set[str] = set()
        current = {node_id}
        result: list[GraphNode] = []
        for _ in range(depth):
            next_level: set[str] = set()
            for nid in current:
                for edge in self._out_edges.get(nid, []):
                    if relation and edge.relation != relation:
                        continue
                    if edge.target not in visited and edge.target != node_id:
                        visited.add(edge.target)
                        node = self._nodes.get(edge.target)
                        if node:
                            result.append(node)
                        next_level.add(edge.target)
                for edge in self._in_edges.get(nid, []):
                    if relation and edge.relation != relation:
                        continue
                    if edge.source not in visited and edge.source != node_id:
                        visited.add(edge.source)
                        node = self._nodes.get(edge.source)
                        if node:
                            result.append(node)
                        next_level.add(edge.source)
            current = next_level
        return result

    def edges_of(self, node_id: str) -> list[GraphEdge]:
        return self._out_edges.get(node_id, []) + self._in_edges.get(node_id, [])

    # ── Translation memory ──────────────────────────────────────────

    @staticmethod
    def normalize_construct(text: str) -> str:
        """Whitespace-insensitive normalization for exact-match lookups."""
        return " ".join(text.split())

    def record_mapping(self, mapping: Mapping) -> None:
        with self._lock:
            key = (
                self.normalize_construct(mapping.source_construct),
                mapping.source_language,
                mapping.target_language,
            )
            existing_id = self._mapping_by_key.get(key)
            if existing_id and existing_id != mapping.id:
                existing = self._mappings.get(existing_id)
                # Conflict: same source construct, different target. A fresh
                # unverified mapping must NOT erase an older verified one.
                # We supersede only when the new mapping has strictly higher
                # confidence (i.e., stronger empirical support). Equal confidence
                # keeps the incumbent for stability.
                if existing and self.normalize_construct(existing.target_construct) != \
                        self.normalize_construct(mapping.target_construct):
                    if mapping.confidence > existing.confidence:
                        existing.superseded_by = mapping.id
                    else:
                        # New mapping is recorded but does not become the canonical
                        # exact-match mapping; existing stays authoritative.
                        pass
            # Only install the new mapping as canonical if it is at least as
            # confident as the incumbent (or there is no incumbent).
            if existing_id is None:
                self._mapping_by_key[key] = mapping.id
            else:
                existing = self._mappings.get(existing_id)
                if existing is None or mapping.confidence >= existing.confidence:
                    self._mapping_by_key[key] = mapping.id
            self._mappings[mapping.id] = mapping
            # Also create graph nodes + edges so mappings are traversable
            src_node = GraphNode(
                id=f"mapping_src:{mapping.id}",
                label="Mapping",
                properties={
                    "construct": mapping.source_construct,
                    "kind": mapping.construct_kind,
                    "language": mapping.source_language,
                },
            )
            tgt_node = GraphNode(
                id=f"mapping_tgt:{mapping.id}",
                label="Mapping",
                properties={
                    "construct": mapping.target_construct,
                    "kind": mapping.construct_kind,
                    "language": mapping.target_language,
                },
            )
            self._nodes[src_node.id] = src_node
            self._out_edges.setdefault(src_node.id, [])
            self._in_edges.setdefault(src_node.id, [])
            self._nodes[tgt_node.id] = tgt_node
            self._out_edges.setdefault(tgt_node.id, [])
            self._in_edges.setdefault(tgt_node.id, [])
            edge = GraphEdge(
                source=src_node.id,
                target=tgt_node.id,
                relation="equivalent_to",
                properties={"mapping_id": mapping.id},
            )
            self._out_edges.setdefault(edge.source, []).append(edge)
            self._in_edges.setdefault(edge.target, []).append(edge)

    def get_mapping(self, mapping_id: str) -> Mapping | None:
        return self._mappings.get(mapping_id)

    def all_mappings(self) -> list[Mapping]:
        return list(self._mappings.values())

    def find_mappings(
        self,
        construct_kind: str | None = None,
        source_language: str | None = None,
        target_language: str | None = None,
        include_superseded: bool = False,
    ) -> list[Mapping]:
        results = []
        for m in self._mappings.values():
            if not include_superseded and m.superseded_by:
                continue
            if construct_kind and m.construct_kind != construct_kind:
                continue
            if source_language and m.source_language != source_language:
                continue
            if target_language and m.target_language != target_language:
                continue
            results.append(m)
        return results

    def find_exact_mapping(
        self,
        source_construct: str,
        source_language: str = "",
        target_language: str = "",
    ) -> Mapping | None:
        """Exact-match (whitespace-insensitive) translation-memory lookup."""
        key = (self.normalize_construct(source_construct), source_language, target_language)
        mapping_id = self._mapping_by_key.get(key)
        if not mapping_id:
            return None
        mapping = self._mappings.get(mapping_id)
        if mapping and mapping.superseded_by:
            return self._mappings.get(mapping.superseded_by)
        return mapping

    def update_mapping_outcome(self, mapping_id: str, success: bool) -> None:
        """Update confidence via verify outcome (Laplace-smoothed success rate)."""
        with self._lock:
            mapping = self._mappings.get(mapping_id)
            if not mapping:
                return
            mapping.use_count += 1
            if success:
                mapping.success_count += 1
            mapping.confidence = (mapping.success_count + 1) / (mapping.use_count + 2)

    @staticmethod
    def _construct_tokens(text: str) -> set[str]:
        """Tokenize a construct for similarity: word tokens plus their
        underscore-split subtokens (deterministic)."""
        words = re.findall(r"\w+", text.lower())
        tokens: set[str] = set(words)
        for w in words:
            tokens.update(p for p in w.split("_") if p)
        return tokens

    def find_similar_mappings(
        self,
        source_construct: str,
        source_language: str = "",
        target_language: str = "",
        top_n: int = 3,
        min_similarity: float = 0.4,
    ) -> list[tuple[Mapping, float]]:
        """Similarity-tier lookup for the unseen-construct path.

        Token-Jaccard over normalized constructs — deterministic, no model.
        Returns (mapping, similarity) sorted by similarity desc, confidence
        desc, so 'close but not identical' constructs are reused as strong
        few-shot context instead of translated cold."""
        query_tokens = self._construct_tokens(self.normalize_construct(source_construct))
        if not query_tokens:
            return []
        scored: list[tuple[Mapping, float]] = []
        for m in self._mappings.values():
            if m.superseded_by:
                continue
            if source_language and m.source_language != source_language:
                continue
            if target_language and m.target_language != target_language:
                continue
            cand_tokens = self._construct_tokens(self.normalize_construct(m.source_construct))
            if not cand_tokens:
                continue
            sim = len(query_tokens & cand_tokens) / len(query_tokens | cand_tokens)
            if sim >= min_similarity:
                scored.append((m, sim))
        scored.sort(key=lambda x: (-x[1], -x[0].confidence, x[0].id))
        return scored[:top_n]

    # ── Topological sort ────────────────────────────────────────────

    def topological_sort(self, node_ids: list[str] | None = None) -> list[str]:
        """Sort nodes by dependency — leaves first (bottom-up)."""
        if node_ids is None:
            node_ids = list(self._nodes.keys())

        # Build dependency graph: node depends on what it calls/imports
        deps: dict[str, set[str]] = {nid: set() for nid in node_ids}
        node_set = set(node_ids)
        for nid in node_ids:
            for edge in self._out_edges.get(nid, []):
                if edge.relation in ("calls", "imports", "depends_on") and edge.target in node_set:
                    deps[nid].add(edge.target)

        sorted_list: list[str] = []
        visited: set[str] = set()
        temp: set[str] = set()

        def visit(nid: str) -> None:
            if nid in visited:
                return
            if nid in temp:
                return  # cycle — skip
            temp.add(nid)
            for dep in deps.get(nid, set()):
                visit(dep)
            temp.discard(nid)
            visited.add(nid)
            sorted_list.append(nid)

        for nid in node_ids:
            visit(nid)

        return sorted_list


def connect(cfg: Any) -> tuple[Any, str]:
    """(driver, "") when Neo4j answers, else (None, reason)."""
    driver = None
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            cfg.uri, auth=(cfg.username, cfg.password), connection_timeout=3, notifications_min_severity="OFF",
        )
        driver.verify_connectivity()
        return driver, ""
    except Exception as e:
        if driver is not None:
            driver.close()
        return None, str(e)[:300]


class CodeGraph:
    """High-level interface to the code property graph + translation memory.

    Abstracts the backend (in-memory or Neo4j) behind a consistent API.
    """

    def __init__(
        self, use_neo4j: bool = False, neo4j_config: Any = None, driver: Any = None, project: str = "",
    ) -> None:
        self._mem = InMemoryGraph()
        self.project = project  # keeps several projects apart in one database
        self.neo4j_error = ""
        self._links: list[tuple[str, str, str]] = []  # (symbol id, relation, target path or mapping id)
        self._neo4j = driver  # injectable for tests
        if driver is None and use_neo4j and neo4j_config:
            self._neo4j, self.neo4j_error = connect(neo4j_config)

    def close(self) -> None:
        if self._neo4j is not None and hasattr(self._neo4j, "close"):
            self._neo4j.close()
            self._neo4j = None

    def _db_id(self, node_id: str) -> str:
        return f"{self.project}:{node_id}" if self.project else node_id

    def clear_project(self) -> None:
        """Remove what an earlier run stored for this project. Mappings stay."""
        if self.project:
            self._neo4j_write(
                "MATCH (n) WHERE (n:Symbol OR n:TargetFile) AND n.project = $project DETACH DELETE n",
                project=self.project,
            )

    def _neo4j_write(self, query: str, **params: Any) -> None:
        """Mirror a write to Neo4j when connected. In-memory stays authoritative
        for reads; failures degrade silently to in-memory-only.

        Only expected driver/connection errors are swallowed. Programming
        errors (NameError, AttributeError, TypeError, SyntaxError) propagate
        so bugs aren't hidden."""
        if self._neo4j is None:
            return
        try:
            with self._neo4j.session() as session:
                session.run(query, **params)
        except (NameError, AttributeError, TypeError, SyntaxError):
            raise  # programming error — must not be swallowed
        except Exception as e:
            self.neo4j_error = str(e)[:300]  # driver/connection error — degraded to in-memory

    @property
    def backend(self) -> str:
        return "neo4j" if self._neo4j else "in-memory"

    def add_symbol(self, symbol: SymbolRef, extra_props: dict | None = None) -> str:
        node_id = self._symbol_id(symbol)
        props = {
            "name": symbol.name,
            "kind": symbol.kind,
            "file": symbol.file_path,
            "language": symbol.language,
            "signature": symbol.signature,
            "qualified_name": symbol.qualified_name,
        }
        if symbol.code:
            props["code"] = symbol.code
        if extra_props:
            props.update(extra_props)
        self._mem.add_node(GraphNode(id=node_id, label=symbol.kind.capitalize(), properties=props))
        self._neo4j_write(
            "MERGE (n:Symbol {id: $id}) SET n += $props",
            id=self._db_id(node_id),
            props={"project": self.project, "status": "pending",
                   **{k: v for k, v in props.items() if isinstance(v, (str, int, float, bool))}},
        )
        return node_id

    def add_relation(
        self,
        source: SymbolRef | str,
        target: SymbolRef | str,
        relation: str,
        props: dict | None = None,
    ) -> None:
        src_id = source if isinstance(source, str) else self._symbol_id(source)
        tgt_id = target if isinstance(target, str) else self._symbol_id(target)
        self._mem.add_edge(GraphEdge(
            source=src_id,
            target=tgt_id,
            relation=relation,
            properties=props or {},
        ))
        self._neo4j_write(
            "MATCH (a:Symbol {id: $src}) MATCH (b:Symbol {id: $tgt}) "
            "MERGE (a)-[r:RELATES {relation: $rel}]->(b)",
            src=self._db_id(src_id), tgt=self._db_id(tgt_id), rel=relation,
        )

    # ── Progress of a migration ─────────────────────────────────────

    def set_status(self, symbol: SymbolRef, status: str) -> None:
        node = self.find_node(symbol)
        if node:
            node.properties["status"] = status
        self._neo4j_write(
            "MATCH (n:Symbol {id: $id}) SET n.status = $status, n.updated_at = datetime()",
            id=self._db_id(self._symbol_id(symbol)), status=status,
        )

    def link_targets(self, symbol: SymbolRef, paths: list[str]) -> None:
        """Remember which target files a unit was written to."""
        node_id = self._symbol_id(symbol)
        self._links += [(node_id, "MIGRATED_TO", p) for p in paths]
        self._neo4j_write(
            "MATCH (s:Symbol {id: $id}) UNWIND $paths AS path "
            "MERGE (f:TargetFile {id: $project + ':' + path}) SET f.path = path, f.project = $project "
            "MERGE (s)-[:MIGRATED_TO]->(f)",
            id=self._db_id(node_id), paths=paths, project=self.project,
        )

    def link_mapping(self, symbol: SymbolRef, mapping_id: str) -> None:
        """Remember which translation-memory entry came from a unit."""
        node_id = self._symbol_id(symbol)
        self._links.append((node_id, "LEARNED", mapping_id))
        self._neo4j_write(
            "MATCH (s:Symbol {id: $id}) MATCH (m:Mapping {id: $mapping}) MERGE (s)-[:LEARNED]->(m)",
            id=self._db_id(node_id), mapping=mapping_id,
        )

    def dependencies(self, symbols: list[SymbolRef]) -> list[tuple[str, str]]:
        """(unit, unit it needs) for the given symbols, by unit name."""
        names = {self._symbol_id(s): s.qualified_name or s.name for s in symbols}
        return sorted({
            (names[e.source], names[e.target])
            for node_id in names for e in self._mem.edges_of(node_id)
            if e.source in names and e.target in names and e.relation in ("calls", "imports", "depends_on")
        })

    def counts(self) -> dict[str, int]:
        """Size of this project's graph, from the database when connected."""
        if self._neo4j is not None:
            try:
                with self._neo4j.session() as session:
                    record = session.run(
                        "OPTIONAL MATCH (s:Symbol {project: $p}) WITH count(s) AS units "
                        "OPTIONAL MATCH (:Symbol {project: $p})-[r:RELATES]->() WITH units, count(r) AS dependencies "
                        "OPTIONAL MATCH (f:TargetFile {project: $p}) WITH units, dependencies, count(f) AS files "
                        "OPTIONAL MATCH (:Symbol {project: $p})-[:LEARNED]->(m:Mapping) "
                        "RETURN units, dependencies, files, count(DISTINCT m) AS mappings",
                        p=self.project,
                    ).single()
                return dict(record)
            except Exception as e:
                self.neo4j_error = str(e)[:300]
        symbols = [n for n in self.all_nodes() if n.label != "Mapping"]
        return {
            "units": len(symbols),
            "dependencies": sum(e.relation != "equivalent_to" for es in self._mem._out_edges.values() for e in es),
            "files": len({t for _, relation, t in self._links if relation == "MIGRATED_TO"}),
            "mappings": len({t for _, relation, t in self._links if relation == "LEARNED"}),
        }

    def get_neighbors(self, symbol: SymbolRef | str, depth: int = 1) -> list[GraphNode]:
        node_id = symbol if isinstance(symbol, str) else self._symbol_id(symbol)
        return self._mem.neighbors(node_id, depth=depth)

    def get_edges(self, symbol: SymbolRef | str) -> list[GraphEdge]:
        node_id = symbol if isinstance(symbol, str) else self._symbol_id(symbol)
        return self._mem.edges_of(node_id)

    def record_mapping(self, mapping: Mapping) -> None:
        self._mem.record_mapping(mapping)
        self._neo4j_write(
            "MERGE (m:Mapping {id: $id}) SET m.source = $source, m.target = $target, "
            "m.kind = $kind, m.confidence = $confidence",
            id=mapping.id,
            source=mapping.source_construct,
            target=mapping.target_construct,
            kind=mapping.construct_kind,
            confidence=mapping.confidence,
        )

    def find_mappings(self, **kwargs) -> list[Mapping]:
        return self._mem.find_mappings(**kwargs)

    def all_mappings(self) -> list[Mapping]:
        return self._mem.all_mappings()

    def get_mapping(self, mapping_id: str) -> Mapping | None:
        return self._mem.get_mapping(mapping_id)

    def find_exact_mapping(
        self,
        source_construct: str,
        source_language: str = "",
        target_language: str = "",
    ) -> Mapping | None:
        return self._mem.find_exact_mapping(source_construct, source_language, target_language)

    def find_similar_mappings(
        self,
        source_construct: str,
        source_language: str = "",
        target_language: str = "",
        top_n: int = 3,
        min_similarity: float = 0.4,
    ) -> list[tuple[Mapping, float]]:
        return self._mem.find_similar_mappings(
            source_construct,
            source_language=source_language,
            target_language=target_language,
            top_n=top_n,
            min_similarity=min_similarity,
        )

    def update_mapping_outcome(self, mapping_id: str, success: bool) -> None:
        self._mem.update_mapping_outcome(mapping_id, success)
        mapping = self._mem.get_mapping(mapping_id)
        if mapping:
            self._neo4j_write(
                "MATCH (m:Mapping {id: $id}) SET m.confidence = $confidence, "
                "m.use_count = $use_count, m.success_count = $success_count",
                id=mapping_id,
                confidence=mapping.confidence,
                use_count=mapping.use_count,
                success_count=mapping.success_count,
            )

    def topological_sort(self, symbols: list[SymbolRef]) -> list[SymbolRef]:
        ids = [self._symbol_id(s) for s in symbols]
        sorted_ids = self._mem.topological_sort(ids)
        id_to_symbol = {self._symbol_id(s): s for s in symbols}
        return [id_to_symbol[i] for i in sorted_ids if i in id_to_symbol]

    def construct_of(self, symbol: SymbolRef) -> str:
        """The text that identifies a unit in translation memory.

        Uses the full source when known: two functions that share a signature
        but differ in their bodies are different constructs."""
        node = self.find_node(symbol)
        code = node.properties.get("code", "") if node else ""
        return code or symbol.code or symbol.signature or symbol.name

    def link_relations(self, symbols: list[SymbolRef], relations: list[tuple[str, str, str]]) -> int:
        """Add an edge for every relation whose two ends are known symbols
        (matched on qualified name). Returns the number of edges added."""
        by_name = {s.qualified_name: s for s in symbols if s.qualified_name and s.kind != "import"}
        added = 0
        for src, relation, tgt in dict.fromkeys(relations):
            if src != tgt and src in by_name and tgt in by_name:
                self.add_relation(by_name[src], by_name[tgt], relation)
                added += 1
        return added

    def find_node(self, symbol: SymbolRef | str) -> GraphNode | None:
        node_id = symbol if isinstance(symbol, str) else self._symbol_id(symbol)
        return self._mem.get_node(node_id)

    def all_nodes(self) -> list[GraphNode]:
        return list(self._mem._nodes.values())

    @staticmethod
    def _symbol_id(symbol: SymbolRef) -> str:
        raw = f"{symbol.file_path}:{symbol.qualified_name or symbol.name}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    @staticmethod
    def make_mapping_id(source: str, target: str) -> str:
        raw = f"{source}→{target}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
