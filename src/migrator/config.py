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
    password: str = ""     # empty: the one `mig db start` generated
    enabled: bool = False


@dataclass
class ModelConfig:
    provider: str = "openai"
    model: str = "gpt-6-luna"
    temperature: float | None = None  # left out unless set: many current models reject it
    max_tokens: int = 32000           # includes hidden reasoning
    api_key: str = ""
    base_url: str = ""
    dimensions: int = 0


@dataclass
class ModelsConfig:
    cheap: ModelConfig = field(default_factory=ModelConfig)
    strong: ModelConfig = field(default_factory=lambda: ModelConfig(model="gpt-6.2-sol"))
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
class ReviewConfig:
    """Code-review agent that checks each proposal before it is applied."""
    enabled: bool = True
    model_tier: str = "strong"

    def __post_init__(self) -> None:
        if self.model_tier not in ("cheap", "strong"):
            raise ValueError(f"review.model_tier must be 'cheap' or 'strong', got {self.model_tier!r}")


@dataclass
class SandboxConfig:
    mode: str = "docker"          # docker | local (local is not isolated)
    require_tests: bool = True    # False accepts changes that only compile
    timeout_seconds: int = 120
    build_timeout_seconds: int = 1800
    memory: str = "3g"
    cpus: float = 2
    network: bool = False
    env_vars: dict[str, str] = field(default_factory=dict)
    workdir: str = ""

    def __post_init__(self) -> None:
        if self.mode not in ("docker", "local"):
            raise ValueError(f"sandbox.mode must be 'docker' or 'local', got {self.mode!r}")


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
    review: ReviewConfig = field(default_factory=ReviewConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    risk_policy: RiskPolicy = field(default_factory=RiskPolicy)
    eval: EvalConfig = field(default_factory=EvalConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    languages: dict[str, dict[str, Any]] = field(default_factory=dict)  # see languages.register_custom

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
            m = raw["models"] or {}
            # A tier that is left out must not send code to a provider the user
            # did not choose, so it never falls back to OpenAI on its own
            if "cheap" in m or "strong" in m:
                cfg.models.cheap = ModelConfig(**(m.get("cheap") or m["strong"]))
                cfg.models.strong = ModelConfig(**(m.get("strong") or m["cheap"]))
                if not any(t.provider == "openai" and not t.base_url for t in (cfg.models.cheap, cfg.models.strong)):
                    cfg.models.embedding = ModelConfig(provider="none", model="")
            if "embedding" in m:
                cfg.models.embedding = ModelConfig(**m["embedding"])
        if "retrieval" in raw:
            cfg.retrieval = RetrievalConfig(**raw["retrieval"])
        if "orchestration" in raw:
            cfg.orchestration = OrchestrationConfig(**raw["orchestration"])
        if "review" in raw:
            cfg.review = ReviewConfig(**raw["review"])
        if "sandbox" in raw:
            cfg.sandbox = SandboxConfig(**raw["sandbox"])
        if "risk_policy" in raw:
            cfg.risk_policy = RiskPolicy(**raw["risk_policy"])
        if "eval" in raw:
            cfg.eval = EvalConfig(**raw["eval"])
        if "observability" in raw:
            cfg.observability = ObservabilityConfig(**raw["observability"])
        cfg.languages = raw.get("languages") or {}
        return cfg
