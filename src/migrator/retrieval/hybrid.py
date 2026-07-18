"""Hybrid retrieval: dense embeddings + BM25, fused via reciprocal rank fusion,
then graph-expanded (neighbors + mappings), then reranked and capped.

Retrieved code is DATA, not instructions. Every retrieved item is attributed
so patches can be traced to their sources.
"""
from __future__ import annotations

import math
import re
import threading
from typing import Sequence

import numpy as np

from ..contracts import Mapping, RetrievedContext, SymbolRef
from ..graph.code_graph import CodeGraph, GraphNode


# ── BM25 ────────────────────────────────────────────────────────────────

class BM25Index:
    """Simple in-memory BM25 index over text documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[str] = []
        self._tokens: list[list[str]] = []
        self._doc_freqs: dict[str, int] = {}
        self._doc_len: list[int] = []
        self._avg_len: float = 0.0
        self._n_docs: int = 0

    def add(self, doc: str) -> int:
        idx = len(self._docs)
        self._docs.append(doc)
        toks = re.findall(r'\w+', doc.lower())
        self._tokens.append(toks)
        self._doc_len.append(len(toks))
        for term in set(toks):
            self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1
        self._n_docs += 1
        self._avg_len = sum(self._doc_len) / max(self._n_docs, 1)
        return idx

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        if self._n_docs == 0:
            return []
        q_terms = set(re.findall(r'\w+', query.lower()))
        scores: list[float] = [0.0] * self._n_docs
        for i, toks in enumerate(self._tokens):
            dl = self._doc_len[i] or 1
            for term in q_terms:
                if term not in self._doc_freqs:
                    continue
                tf = toks.count(term)
                if tf == 0:
                    continue
                idf = math.log(1 + (self._n_docs - self._doc_freqs[term] + 0.5) /
                               (self._doc_freqs[term] + 0.5))
                score = idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self._avg_len))
                scores[i] += score
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])
        return [(i, s) for i, s in ranked[:top_k] if s > 0]


# ── Dense index ──────────────────────────────────────────────────────────

class DenseIndex:
    """Simple numpy-based dense vector index using cosine similarity."""

    def __init__(self, dim: int = 1536) -> None:
        self.dim = dim
        self._vectors: np.ndarray | None = None
        self._ids: list[int] = []

    def add(self, vec: list[float], doc_id: int) -> None:
        arr = np.array([vec], dtype=np.float32)
        if self._vectors is None:
            self._vectors = arr
        else:
            self._vectors = np.vstack([self._vectors, arr])
        self._ids.append(doc_id)

    def search(self, query_vec: list[float], top_k: int = 20) -> list[tuple[int, float]]:
        if self._vectors is None or len(self._ids) == 0:
            return []
        q = np.array(query_vec, dtype=np.float32)
        # cosine similarity
        norms = np.linalg.norm(self._vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        q_norm = np.linalg.norm(q) or 1.0
        sims = (self._vectors @ q) / (norms.squeeze() * q_norm)
        ranked = sorted(zip(self._ids, sims.tolist()), key=lambda x: -x[1])
        return ranked[:top_k]


# ── Reciprocal rank fusion ───────────────────────────────────────────────

def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked lists into a single ranking via weighted RRF."""
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    scores: dict[int, float] = {}
    for ranked, w in zip(ranked_lists, weights):
        for rank, (doc_id, _) in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


# ── Token estimation ─────────────────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


# ── Retriever ────────────────────────────────────────────────────────────

class Retriever:
    """Hybrid retrieval with graph expansion and reranking.

    Pipeline:
    1. Hybrid text search (dense + BM25, fused via RRF)
    2. Graph expansion (pull neighbors + equivalent_to mappings)
    3. Rerank and cap to context budget
    """

    def __init__(
        self,
        graph: CodeGraph,
        embed_fn=None,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        top_k_hybrid: int = 20,
        top_k_rerank: int = 5,
        graph_expansion_depth: int = 1,
        context_budget_tokens: int = 12000,
    ) -> None:
        self.graph = graph
        self.embed_fn = embed_fn  # callable(str) -> list[float]
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.top_k_hybrid = top_k_hybrid
        self.top_k_rerank = top_k_rerank
        self.graph_expansion_depth = graph_expansion_depth
        self.context_budget_tokens = context_budget_tokens
        self._bm25 = BM25Index()
        self._dense = DenseIndex()
        self._code_docs: list[str] = []
        self._doc_symbols: list[SymbolRef | None] = []
        self._mapping_bm25 = BM25Index()
        self._mapping_dense = DenseIndex()
        self._mapping_docs: list[Mapping] = []
        self._lock = threading.Lock()

    def index_code(self, symbol: SymbolRef, code: str) -> None:
        doc_id = len(self._code_docs)
        self._code_docs.append(code)
        self._doc_symbols.append(symbol)
        self._bm25.add(code)
        if self.embed_fn:
            vec = self.embed_fn(code)
            self._dense.add(vec, doc_id)

    def index_mappings(self, mappings: Sequence[Mapping]) -> None:
        with self._lock:
            for m in mappings:
                text = f"{m.source_construct}\n---\n{m.target_construct}"
                self._mapping_docs.append(m)
                self._mapping_bm25.add(text)
                if self.embed_fn and m.embedding:
                    self._mapping_dense.add(m.embedding, len(self._mapping_docs) - 1)
                elif self.embed_fn:
                    vec = self.embed_fn(text)
                    self._mapping_dense.add(vec, len(self._mapping_docs) - 1)

    def retrieve(self, unit: SymbolRef, unit_code: str = "") -> RetrievedContext:
        # 1. Hybrid search over code
        code_results = self._hybrid_code_search(unit_code or unit.name, unit)
        # 2. Hybrid search over mappings
        mapping_results = self._hybrid_mapping_search(unit_code or unit.name)
        # 3. Graph expansion
        neighbors = self.graph.get_neighbors(unit, depth=self.graph_expansion_depth)
        neighbor_code = self._collect_neighbor_code(neighbors)
        # 4. Rerank and cap
        top_code = self._rerank_code(code_results, unit_code)
        top_mappings = mapping_results[:self.top_k_rerank]
        # 5. Build context within budget
        ctx = self._build_context(unit, top_code, top_mappings, neighbors, neighbor_code)
        return ctx

    def _hybrid_code_search(self, query: str, unit: SymbolRef) -> list[tuple[int, float]]:
        bm25_results = self._bm25.search(query, top_k=self.top_k_hybrid)
        dense_results: list[tuple[int, float]] = []
        if self.embed_fn and self._dense._vectors is not None:
            qvec = self.embed_fn(query)
            dense_results = self._dense.search(qvec, top_k=self.top_k_hybrid)
        if not dense_results:
            return bm25_results
        fused = reciprocal_rank_fusion(
            [bm25_results, dense_results],
            weights=[self.bm25_weight, self.dense_weight],
        )
        return fused[:self.top_k_hybrid]

    def _hybrid_mapping_search(self, query: str) -> list[Mapping]:
        bm25_results = self._mapping_bm25.search(query, top_k=self.top_k_hybrid)
        dense_results: list[tuple[int, float]] = []
        if self.embed_fn and self._mapping_dense._vectors is not None:
            qvec = self.embed_fn(query)
            dense_results = self._mapping_dense.search(qvec, top_k=self.top_k_hybrid)
        if not dense_results:
            fused_ids = [i for i, _ in bm25_results]
        else:
            fused = reciprocal_rank_fusion(
                [bm25_results, dense_results],
                weights=[self.bm25_weight, self.dense_weight],
            )
            fused_ids = [i for i, _ in fused]
        results = [self._mapping_docs[i] for i in fused_ids if i < len(self._mapping_docs)]
        # Exclude superseded mappings — a newer conflicting mapping replaced them
        return [m for m in results if not m.superseded_by]

    def _collect_neighbor_code(self, neighbors: list[GraphNode]) -> list[str]:
        code_snippets: list[str] = []
        for n in neighbors:
            snippet = n.properties.get("code", n.properties.get("signature", ""))
            if snippet:
                code_snippets.append(f"// {n.label}: {n.properties.get('name', '')}\n{snippet}")
        return code_snippets

    def _rerank_code(self, results: list[tuple[int, float]], query: str) -> list[tuple[int, float]]:
        # Simple rerank: boost results that share file path with the query unit
        # In production, this would use a cross-encoder reranker model
        return results[:self.top_k_rerank]

    def _build_context(
        self,
        unit: SymbolRef,
        code_results: list[tuple[int, float]],
        mappings: list[Mapping],
        neighbors: list[GraphNode],
        neighbor_code: list[str],
    ) -> RetrievedContext:
        source_code = ""
        scores: dict[str, float] = {}
        for doc_id, score in code_results:
            if doc_id < len(self._code_docs):
                source_code += self._code_docs[doc_id] + "\n\n"
                scores[f"code_{doc_id}"] = score

        # Cap to context budget
        total_tokens = estimate_tokens(source_code)
        for nc in neighbor_code:
            total_tokens += estimate_tokens(nc)
        for m in mappings:
            total_tokens += estimate_tokens(m.source_construct + m.target_construct)

        # Trim if over budget (keep mappings first, then neighbors, then code)
        while total_tokens > self.context_budget_tokens and neighbor_code:
            neighbor_code.pop()
            total_tokens = estimate_tokens(source_code)
            for nc in neighbor_code:
                total_tokens += estimate_tokens(nc)
            for m in mappings:
                total_tokens += estimate_tokens(m.source_construct + m.target_construct)

        graph_relations = [
            {"source": e.source, "target": e.target, "relation": e.relation}
            for e in self.graph.get_edges(unit)
        ]

        return RetrievedContext(
            unit=unit,
            source_code=source_code.strip(),
            neighbors=[SymbolRef(
                name=n.properties.get("name", ""),
                kind=n.properties.get("kind", ""),
                file_path=n.properties.get("file", ""),
                language=n.properties.get("language", ""),
                signature=n.properties.get("signature", ""),
            ) for n in neighbors],
            neighbor_code=neighbor_code,
            mappings=mappings,
            graph_relations=graph_relations,
            retrieval_scores=scores,
            token_count=total_tokens,
        )
