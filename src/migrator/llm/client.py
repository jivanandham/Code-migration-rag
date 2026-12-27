"""LLM client with multi-provider support, model routing, and structured output.

Supports:
  - openai       (default, also works for any OpenAI-compatible endpoint)
  - anthropic    (Claude models via anthropic SDK)
  - gemini       (Google Gemini models via google-genai SDK)
  - ollama       (local open models via Ollama's OpenAI-compatible API)
  - openai-compat (generic OpenAI-compatible: vLLM, LM Studio, Together, Groq, etc.)

Wraps every model call like an unreliable dependency: timeouts, malformed
output, rate limits all surface as exceptions that the orchestrator can retry.
"""
from __future__ import annotations

import json
import os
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


class MalformedOutputError(LLMError):
    """The model replied, but the reply cannot be used. Carries the response
    so that its cost is still accounted for."""

    def __init__(self, message: str, response: LLMResponse | None = None) -> None:
        super().__init__(message, retryable=True)
        self.response = response


def parse_json_object(resp: LLMResponse) -> dict[str, Any]:
    """Read the JSON object in a reply, ignoring code fences or prose around it."""
    decoder = json.JSONDecoder(strict=False)  # allow raw newlines inside strings
    error = "no JSON object found"
    # The first brace may belong to the prose, so try a few candidates
    start = resp.content.find("{")
    for _ in range(5):
        if start < 0:
            break
        try:
            value, _end = decoder.raw_decode(resp.content, start)
            if value:
                return value
        except json.JSONDecodeError as e:
            error = str(e)
            # A long failed parse is the real object, broken or cut off; do not
            # go on to pick up some smaller object nested inside it
            if e.pos - start > 40:
                break
        start = resp.content.find("{", start + 1)
    raise MalformedOutputError(
        f"Malformed JSON output ({error}): {resp.content[:200]!r}", response=resp,
    )


# ── Provider backends ────────────────────────────────────────────────────

class _OpenAICompatBackend:
    """Works with OpenAI, Ollama, vLLM, LM Studio, Together, Groq, etc.
    Any endpoint that speaks the OpenAI chat completions API."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        try:
            from openai import OpenAI
            kwargs: dict[str, Any] = {}
            api_key = cfg.api_key or self._default_api_key()
            if api_key:
                kwargs["api_key"] = api_key
            base_url = cfg.base_url or self._default_base_url()
            if base_url:
                kwargs["base_url"] = base_url
            self._client = OpenAI(**kwargs)
        except Exception:
            self._client = None

    def _default_api_key(self) -> str:
        if self.cfg.provider == "openai":
            return os.environ.get("OPENAI_API_KEY", "")
        if self.cfg.provider == "groq":
            return os.environ.get("GROQ_API_KEY", "")
        if self.cfg.provider == "together":
            return os.environ.get("TOGETHER_API_KEY", "")
        # ollama, vLLM, LM Studio — no key needed
        return ""

    def _default_base_url(self) -> str:
        if self.cfg.provider == "ollama":
            return os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        if self.cfg.provider == "groq":
            return "https://api.groq.com/openai/v1"
        if self.cfg.provider == "together":
            return "https://api.together.xyz/v1"
        if self.cfg.provider == "openai-compat":
            return os.environ.get("LLM_BASE_URL", "")
        return ""

    @property
    def available(self) -> bool:
        return self._client is not None

    def call(
        self, messages: list[dict[str, str]], cfg: ModelConfig, timeout: float
    ) -> LLMResponse:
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
        cost = LLMClient._estimate_cost(cfg.model, tokens_in, tokens_out)
        return LLMResponse(
            content=content,
            model=cfg.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency,
            raw=resp,
        )


class _AnthropicBackend:
    """Anthropic Claude via the anthropic SDK."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        try:
            import anthropic
            api_key = cfg.api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            if api_key:
                self._client = anthropic.Anthropic(api_key=api_key)
        except Exception:
            self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def call(
        self, messages: list[dict[str, str]], cfg: ModelConfig, timeout: float
    ) -> LLMResponse:
        t0 = time.time()
        # Convert OpenAI-style messages to Anthropic format
        system_msg = ""
        user_msgs: list[dict[str, str]] = []
        for m in messages:
            if m["role"] == "system":
                system_msg += m["content"] + "\n"
            else:
                user_msgs.append(m)

        resp = self._client.messages.create(
            model=cfg.model,
            system=system_msg.strip() or None,
            messages=user_msgs,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=timeout,
        )
        latency = (time.time() - t0) * 1000
        content = resp.content[0].text if resp.content else ""
        tokens_in = resp.usage.input_tokens if resp.usage else 0
        tokens_out = resp.usage.output_tokens if resp.usage else 0
        cost = LLMClient._estimate_cost(cfg.model, tokens_in, tokens_out)
        return LLMResponse(
            content=content,
            model=cfg.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency,
            raw=resp,
        )


class _GeminiBackend:
    """Google Gemini via the google-genai SDK.

    Uses the unified `google.genai` client which supports both the Gemini
    Developer API and Vertex AI. API key is read from config, the
    GEMINI_API_KEY env var, or GOOGLE_API_KEY env var.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        self._types = None
        try:
            from google import genai
            from google.genai import types
            self._types = types
            api_key = cfg.api_key or os.environ.get(
                "GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "")
            )
            if api_key:
                self._client = genai.Client(api_key=api_key)
            elif cfg.base_url:
                # Vertex AI or custom endpoint
                self._client = genai.Client(api_key="dummy")
            else:
                # Try default credentials (Vertex AI)
                self._client = genai.Client(api_key="dummy")
        except Exception:
            self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None and self._types is not None

    def call(
        self, messages: list[dict[str, str]], cfg: ModelConfig, timeout: float
    ) -> LLMResponse:
        types = self._types
        t0 = time.time()

        # Convert OpenAI-style messages to Gemini format
        system_instruction = ""
        contents: list = []
        for m in messages:
            if m["role"] == "system":
                system_instruction += m["content"] + "\n"
            else:
                # Gemini uses "user" and "model" roles
                role = "model" if m["role"] == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part(text=m["content"])],
                    )
                )

        config = types.GenerateContentConfig(
            temperature=cfg.temperature,
            max_output_tokens=cfg.max_tokens,
        )
        if system_instruction.strip():
            config.system_instruction = system_instruction.strip()

        resp = self._client.models.generate_content(
            model=cfg.model,
            contents=contents if contents else "Hello",
            config=config,
        )
        latency = (time.time() - t0) * 1000

        content = resp.text or ""
        tokens_in = 0
        tokens_out = 0
        if resp.usage_metadata:
            tokens_in = getattr(resp.usage_metadata, "prompt_token_count", 0) or 0
            tokens_out = getattr(resp.usage_metadata, "candidates_token_count", 0) or 0

        cost = LLMClient._estimate_cost(cfg.model, tokens_in, tokens_out)
        return LLMResponse(
            content=content,
            model=cfg.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            latency_ms=latency,
            raw=resp,
        )


# Provider registry
_PROVIDERS = {
    "openai": _OpenAICompatBackend,
    "openai-compat": _OpenAICompatBackend,
    "ollama": _OpenAICompatBackend,
    "vllm": _OpenAICompatBackend,
    "lmstudio": _OpenAICompatBackend,
    "groq": _OpenAICompatBackend,
    "together": _OpenAICompatBackend,
    "anthropic": _AnthropicBackend,
    "gemini": _GeminiBackend,
}


class LLMClient:
    """Multi-provider LLM client with retry and structured output support.

    Provider is determined by the `provider` field in ModelConfig.
    Supported: openai, anthropic, gemini, ollama, vllm, lmstudio, groq,
    together, openai-compat (any OpenAI-compatible endpoint).
    Falls back to mock mode if no provider SDK / API key is available.
    """

    def __init__(self, cheap: ModelConfig, strong: ModelConfig) -> None:
        self.cheap = cheap
        self.strong = strong
        self._backends: dict[str, Any] = {}
        self._init_backends()

    def _init_backends(self) -> None:
        for tier_cfg in (self.cheap, self.strong):
            provider = tier_cfg.provider or "openai"
            if provider not in self._backends:
                backend_cls = _PROVIDERS.get(provider, _OpenAICompatBackend)
                try:
                    backend = backend_cls(tier_cfg)
                    self._backends[provider] = backend
                except Exception:
                    self._backends[provider] = None

    def _get_backend(self, cfg: ModelConfig) -> Any:
        provider = cfg.provider or "openai"
        return self._backends.get(provider)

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
                time.sleep(2 ** attempt)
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
        return parse_json_object(resp), resp

    def _call(self, messages: list[dict[str, str]], cfg: ModelConfig, timeout: float) -> LLMResponse:
        backend = self._get_backend(cfg)
        if backend is None or not backend.available:
            return self._mock_call(messages, cfg)
        try:
            return backend.call(messages, cfg, timeout)
        except Exception as e:
            err_str = str(e).lower()
            if "rate" in err_str or "timeout" in err_str or "overloaded" in err_str:
                raise LLMError(str(e), retryable=True)
            raise LLMError(str(e), retryable=False)

    def _mock_call(self, messages: list[dict[str, str]], cfg: ModelConfig) -> LLMResponse:
        """Fallback when no provider SDK / API key is configured."""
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
        rates = {
            # OpenAI
            "gpt-4o": (0.0025, 0.01),
            "gpt-4o-mini": (0.00015, 0.0006),
            # Anthropic
            "claude-3-5-sonnet-20241022": (0.003, 0.015),
            "claude-3-5-haiku-20241022": (0.0008, 0.004),
            # Google Gemini
            "gemini-2.5-pro": (0.00125, 0.01),
            "gemini-2.5-flash": (0.00015, 0.0006),
            "gemini-2.0-flash": (0.0001, 0.0004),
            "gemini-2.0-flash-lite": (0.000075, 0.0003),
            "gemini-1.5-pro": (0.00125, 0.005),
            "gemini-1.5-flash": (0.000075, 0.0003),
            # Local — free
            "llama3.1:8b": (0.0, 0.0),
            "llama3.1:70b": (0.0, 0.0),
            "qwen2.5-coder:7b": (0.0, 0.0),
            "deepseek-coder-v2:16b": (0.0, 0.0),
        }
        in_rate, out_rate = rates.get(model, (0.001, 0.002))
        return (tokens_in / 1000 * in_rate) + (tokens_out / 1000 * out_rate)


class EmbeddingClient:
    """Embedding API client for dense retrieval.

    Supports OpenAI, Google Gemini, and any OpenAI-compatible embedding
    endpoint (Ollama, vLLM, etc.). Falls back to deterministic mock
    embeddings offline.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        self._gemini_client = None
        provider = cfg.provider or "openai"

        if provider == "gemini":
            try:
                from google import genai
                api_key = cfg.api_key or os.environ.get(
                    "GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY", "")
                )
                if api_key:
                    self._gemini_client = genai.Client(api_key=api_key)
            except Exception:
                self._gemini_client = None
        else:
            try:
                from openai import OpenAI
                kwargs: dict[str, Any] = {}
                api_key = cfg.api_key or os.environ.get("OPENAI_API_KEY", "")
                if api_key:
                    kwargs["api_key"] = api_key
                base_url = cfg.base_url
                if not base_url and provider == "ollama":
                    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
                if base_url:
                    kwargs["base_url"] = base_url
                self._client = OpenAI(**kwargs)
            except Exception:
                self._client = None

    def embed(self, text: str) -> list[float]:
        # Gemini embeddings path
        if self._gemini_client is not None:
            return self._embed_gemini(text)
        # OpenAI-compatible path
        if self._client is None:
            return self._mock_embed(text, self.cfg.model)
        try:
            resp = self._client.embeddings.create(
                input=text,
                model=self.cfg.model,
            )
            return resp.data[0].embedding
        except Exception:
            return self._mock_embed(text, self.cfg.model)

    def _embed_gemini(self, text: str) -> list[float]:
        """Generate embeddings using the Google Gemini embed_content API."""
        try:
            resp = self._gemini_client.models.embed_content(
                model=self.cfg.model,
                contents=text,
            )
            return resp.embeddings[0].values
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
        import math
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
