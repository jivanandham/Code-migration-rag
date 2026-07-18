"""Configuration loading and access."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Neo4jConfig:
    uri: str = "bolt://localhost:7687"
    username: str = "neo4j"
    password: str = "password"


@dataclass
class ModelConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 4096
    api_key: str = ""
    base_url: str = ""
    dimensions: int = 0


@dataclass
class ModelsConfig:
    cheap: ModelConfig = field(default_factory=ModelConfig)
    strong: ModelConfig = field(default_factory=lambda: ModelConfig(model="gpt-4o", max_tokens=8192))
    embedding: ModelConfig = field(default_factory=lambda: ModelConfig(model="text-embedding-3-small"))


@dataclass
class RetrievalConfig:
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    top_k_hybrid: int = 20
    top_k_rerank: int = 5
    graph_expansion_depth: int = 1
    context_budget_tokens: int = 12000
    min_neighbors: int = 2


@dataclass
class OrchestrationConfig:
    max_retries: int = 3
    retry_escalation_model: bool = True
    parallel_units: bool = False


@dataclass
class SandboxConfig:
    timeout_seconds: int = 120
    network: bool = False
    env_vars: dict[str, str] = field(default_factory=dict)
    workdir: str = ""


@dataclass
class RiskPolicy:
    high_risk_patterns: list[str] = field(default_factory=list)
    require_approval: bool = True
    auto_merge_low_risk: bool = False


@dataclass
class EvalConfig:
    testset_path: str = "tests/cases.yaml"
    metrics: list[str] = field(default_factory=list)


@dataclass
class ObservabilityConfig:
    trace_dir: str = "traces/"
    log_level: str = "INFO"
    mask_secrets: bool = True


@dataclass
class Config:
    neo4j: Neo4jConfig = field(default_factory=Neo4jConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    orchestration: OrchestrationConfig = field(default_factory=OrchestrationConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    risk_policy: RiskPolicy = field(default_factory=RiskPolicy)
    eval: EvalConfig = field(default_factory=EvalConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        p = Path(path)
        if not p.exists():
            return cls()
        raw: dict[str, Any] = yaml.safe_load(p.read_text()) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        cfg = cls()
        if "neo4j" in raw:
            cfg.neo4j = Neo4jConfig(**raw["neo4j"])
        if "models" in raw:
            m = raw["models"]
            if "cheap" in m:
                cfg.models.cheap = ModelConfig(**m["cheap"])
            if "strong" in m:
                cfg.models.strong = ModelConfig(**m["strong"])
            if "embedding" in m:
                cfg.models.embedding = ModelConfig(**m["embedding"])
        if "retrieval" in raw:
            cfg.retrieval = RetrievalConfig(**raw["retrieval"])
        if "orchestration" in raw:
            cfg.orchestration = OrchestrationConfig(**raw["orchestration"])
        if "sandbox" in raw:
            cfg.sandbox = SandboxConfig(**raw["sandbox"])
        if "risk_policy" in raw:
            cfg.risk_policy = RiskPolicy(**raw["risk_policy"])
        if "eval" in raw:
            cfg.eval = EvalConfig(**raw["eval"])
        if "observability" in raw:
            cfg.observability = ObservabilityConfig(**raw["observability"])
        return cfg
