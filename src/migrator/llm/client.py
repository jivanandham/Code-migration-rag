"""LLM client with model routing (cheap vs strong) and structured output.

Wraps every model call like an unreliable dependency: timeouts, malformed
output, rate limits all surface as exceptions that the orchestrator can retry.
"""
from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel

from ..config import ModelConfig


class LLMError(Exception):
    """Wrapping all model-call failures (timeout, malformed, rate limit)."""
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class LLMResponse(BaseModel):
    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    latency_ms: float = 0.0
    raw: Any = None


class LLMClient:
    """OpenAI-compatible client with retry and structured output support."""

    def __init__(self, cheap: ModelConfig, strong: ModelConfig) -> None:
        self.cheap = cheap
        self.strong = strong
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            from openai import OpenAI
            kwargs: dict[str, Any] = {}
            if self.cheap.api_key:
                kwargs["api_key"] = self.cheap.api_key
            if self.cheap.base_url:
                kwargs["base_url"] = self.cheap.base_url
            self._client = OpenAI(**kwargs)
        except Exception:
            self._client = None  # will use mock mode

    def complete(
        self,
        messages: list[dict[str, str]],
        model_tier: str = "cheap",
        max_retries: int = 3,
        timeout: float = 60.0,
    ) -> LLMResponse:
        cfg = self.cheap if model_tier == "cheap" else self.strong
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                return self._call(messages, cfg, timeout)
            except LLMError as e:
                last_err = e
                if not e.retryable or attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)  # exponential backoff
            except Exception as e:
                last_err = e
                if attempt == max_retries - 1:
                    raise LLMError(str(e), retryable=False)
                time.sleep(2 ** attempt)
        raise LLMError(f"Exhausted retries: {last_err}", retryable=False)

    def complete_json(
        self,
        messages: list[dict[str, str]],
        model_tier: str = "cheap",
        max_retries: int = 3,
    ) -> dict[str, Any]:
        parsed, _ = self.complete_json_verbose(messages, model_tier=model_tier, max_retries=max_retries)
        return parsed

    def complete_json_verbose(
        self,
        messages: list[dict[str, str]],
        model_tier: str = "cheap",
        max_retries: int = 3,
    ) -> tuple[dict[str, Any], LLMResponse]:
        """Structured output plus the full response (tokens/cost/latency)."""
        resp = self.complete(messages, model_tier=model_tier, max_retries=max_retries)
        try:
            return json.loads(resp.content), resp
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            content = resp.content
            if "```json" in content:
                start = content.index("```json") + 7
                end = content.index("```", start)
                return json.loads(content[start:end]), resp
            if "```" in content:
                start = content.index("```") + 3
                end = content.index("```", start)
                return json.loads(content[start:end]), resp
            raise LLMError(f"Malformed JSON output: {resp.content[:200]}", retryable=True)

    def _call(self, messages: list[dict[str, str]], cfg: ModelConfig, timeout: float) -> LLMResponse:
        if self._client is None:
            return self._mock_call(messages, cfg)
        try:
            t0 = time.time()
            resp = self._client.chat.completions.create(
                model=cfg.model,
                messages=messages,
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                timeout=timeout,
            )
            latency = (time.time() - t0) * 1000
            content = resp.choices[0].message.content or ""
            tokens_in = resp.usage.prompt_tokens if resp.usage else 0
            tokens_out = resp.usage.completion_tokens if resp.usage else 0
            cost = self._estimate_cost(cfg.model, tokens_in, tokens_out)
            return LLMResponse(
                content=content,
                model=cfg.model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost=cost,
                latency_ms=latency,
                raw=resp,
            )
        except Exception as e:
            err_str = str(e).lower()
            if "rate" in err_str or "timeout" in err_str or "overloaded" in err_str:
                raise LLMError(str(e), retryable=True)
            raise LLMError(str(e), retryable=False)

    def _mock_call(self, messages: list[dict[str, str]], cfg: ModelConfig) -> LLMResponse:
        """Fallback when no API key is configured — returns a placeholder."""
        return LLMResponse(
            content='{"placeholder": true, "message": "No LLM API configured"}',
            model=cfg.model,
            tokens_in=100,
            tokens_out=50,
            cost=0.0,
            latency_ms=1.0,
        )

    @staticmethod
    def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
        # Rough cost estimates per 1K tokens
        rates = {
            "gpt-4o": (0.0025, 0.01),
            "gpt-4o-mini": (0.00015, 0.0006),
        }
        in_rate, out_rate = rates.get(model, (0.001, 0.002))
        return (tokens_in / 1000 * in_rate) + (tokens_out / 1000 * out_rate)


class EmbeddingClient:
    """Embedding API client for dense retrieval."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        try:
            from openai import OpenAI
            kwargs: dict[str, Any] = {}
            if cfg.api_key:
                kwargs["api_key"] = cfg.api_key
            if cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            self._client = OpenAI(**kwargs)
        except Exception:
            self._client = None

    def embed(self, text: str) -> list[float]:
        if self._client is None:
            # Deterministic mock embedding for offline use
            return self._mock_embed(text, self.cfg.model)

        try:
            resp = self._client.embeddings.create(
                input=text,
                model=self.cfg.model,
            )
            return resp.data[0].embedding
        except Exception:
            return self._mock_embed(text, self.cfg.model)

    @staticmethod
    def _mock_embed(text: str, model: str, dim: int = 1536) -> list[float]:
        import hashlib
        import struct
        h = hashlib.sha256(text.encode()).digest()
        vec = []
        for i in range(0, dim, 4):
            chunk = h[(i // 4) % len(h):(i // 4) % len(h) + 4]
            if len(chunk) < 4:
                chunk = chunk + h[:4 - len(chunk)]
            val = struct.unpack('<f', chunk)[0]
            vec.append(val)
        # Normalize
        import math
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
