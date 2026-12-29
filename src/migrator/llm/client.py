"""LLM client with multi-provider support, model routing, and structured output.

Supports:
  - openai       (default, also works for any OpenAI-compatible endpoint)
  - anthropic    (Claude models via anthropic SDK)
  - gemini       (Google Gemini models via google-genai SDK)
  - ollama       (local open models via Ollama's OpenAI-compatible API)
  - vllm, lmstudio (local servers, OpenAI-compatible)
  - groq, together (hosted open models)
  - openai-compat (any other OpenAI-compatible server; needs a base_url)

Wraps every model call like an unreliable dependency: timeouts, malformed
output, rate limits all surface as exceptions that the orchestrator can retry.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from typing import Any
from urllib.parse import urlparse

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
    truncated: bool = False  # stopped at max_tokens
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
    if resp.truncated:
        raise MalformedOutputError(
            f"{resp.model} hit its output limit before finishing the reply. "
            "Raise max_tokens for this model; hidden reasoning counts towards it.", response=resp,
        )
    raise MalformedOutputError(
        f"Malformed JSON output ({error}): {resp.content[:200]!r}", response=resp,
    )


# ── Providers ────────────────────────────────────────────────────────────

# Reasoning models and local models can take minutes for one reply
CALL_TIMEOUT = 600.0


@dataclass(frozen=True)
class Provider:
    key_env: tuple[str, ...] = ()    # none: a key is optional (local servers)
    base_url: str = ""
    base_url_env: str = ""
    forces_json: bool = False  # can be told to produce nothing but valid JSON
    sdk: str = "openai"
    extra: str = ""                  # pip extra that installs the SDK


# LM Studio accepts only this form, not {"type": "json_object"}
ANY_JSON_OBJECT = {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object"}}}

PROVIDERS = {
    "openai": Provider(("OPENAI_API_KEY",), base_url_env="OPENAI_BASE_URL"),
    "gemini": Provider(("GEMINI_API_KEY", "GOOGLE_API_KEY"), sdk="google.genai", extra="gemini"),
    "anthropic": Provider(("ANTHROPIC_API_KEY",), sdk="anthropic", extra="anthropic"),
    "groq": Provider(("GROQ_API_KEY",), "https://api.groq.com/openai/v1"),
    "together": Provider(("TOGETHER_API_KEY",), "https://api.together.xyz/v1"),
    "ollama": Provider((), "http://localhost:11434/v1", "OLLAMA_BASE_URL", forces_json=True),
    "lmstudio": Provider((), "http://localhost:1234/v1", forces_json=True),
    "vllm": Provider((), "http://localhost:8000/v1", forces_json=True),
    "openai-compat": Provider((), "", "LLM_BASE_URL"),
}


def api_key_of(cfg: ModelConfig) -> str:
    """The key for this provider only: another provider's key is never used."""
    provider = PROVIDERS.get(cfg.provider)
    keys = [cfg.api_key, *(os.environ.get(name, "") for name in provider.key_env)] if provider else []
    return next((k for k in keys if k), "")


def base_url_of(cfg: ModelConfig) -> str:
    """The server to contact. Empty means the SDK's own default."""
    provider = PROVIDERS.get(cfg.provider)
    if provider is None:
        return ""
    return cfg.base_url or os.environ.get(provider.base_url_env, "") or provider.base_url


def setup_problem(cfg: ModelConfig) -> str:
    """Why this model cannot be called, or "" if it is ready."""
    provider = PROVIDERS.get(cfg.provider)
    if provider is None:
        return f"unknown provider {cfg.provider!r}; use one of: {', '.join(PROVIDERS)}"
    if cfg.provider == "openai-compat" and not base_url_of(cfg):
        return "provider openai-compat needs a base_url, for example http://localhost:8000/v1"
    if provider.key_env and not api_key_of(cfg):
        return f"no API key for {cfg.provider}; set {' or '.join(provider.key_env)}"
    try:
        installed = find_spec(provider.sdk) is not None
    except ModuleNotFoundError:
        installed = False
    if not installed:
        return f'the {cfg.provider} SDK is not installed; run: pip install -e ".[{provider.extra}]"'
    return ""


def destination(cfg: ModelConfig) -> str:
    """Host that receives the prompts, source code included."""
    return urlparse(base_url_of(cfg)).netloc or {
        "gemini": "generativelanguage.googleapis.com", "anthropic": "api.anthropic.com",
    }.get(cfg.provider, "api.openai.com")


def _openai_client(cfg: ModelConfig) -> Any:
    """Client for any OpenAI-compatible server, or None if it is not set up.

    Key and URL are always passed on: left out, the SDK falls back to
    OPENAI_API_KEY and api.openai.com, whatever the provider is."""
    if setup_problem(cfg):
        return None
    from openai import OpenAI
    return OpenAI(
        api_key=api_key_of(cfg) or "not-needed",
        base_url=base_url_of(cfg) or "https://api.openai.com/v1",
    )


def _gemini_client(cfg: ModelConfig) -> Any:
    if setup_problem(cfg):
        return None
    from google import genai
    from google.genai import types
    url = base_url_of(cfg)
    return genai.Client(api_key=api_key_of(cfg), http_options=types.HttpOptions(base_url=url) if url else None)


# ── Provider backends ────────────────────────────────────────────────────

class _OpenAICompatBackend:
    """Works with OpenAI, Ollama, vLLM, LM Studio, Together, Groq, etc.
    Any endpoint that speaks the OpenAI chat completions API."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        self._client = _openai_client(cfg)

    @property
    def available(self) -> bool:
        return self._client is not None

    def call(
        self, messages: list[dict[str, str]], cfg: ModelConfig, timeout: float
    ) -> LLMResponse:
        t0 = time.time()
        # OpenAI's reasoning models reject max_tokens; other servers may not
        # know its replacement
        openai_host = destination(cfg).endswith("openai.com")
        limit = "max_completion_tokens" if openai_host else "max_tokens"
        options: dict[str, Any] = {limit: cfg.max_tokens}
        if cfg.temperature is not None:
            options["temperature"] = cfg.temperature
        send = partial(self._client.chat.completions.create, model=cfg.model, messages=messages, timeout=timeout)
        if PROVIDERS[cfg.provider].forces_json:
            from openai import BadRequestError
            # Small models often forget to escape quotes in code. Every agent asks for a JSON object
            try:
                resp = send(**options, response_format=ANY_JSON_OBJECT)
            except BadRequestError:  # this server or model cannot do it
                resp = send(**options)
        else:
            resp = send(**options)
        latency = (time.time() - t0) * 1000
        content = resp.choices[0].message.content or ""
        tokens_in = resp.usage.prompt_tokens if resp.usage else 0
        tokens_out = resp.usage.completion_tokens if resp.usage else 0
        return LLMResponse(
            content=content,
            model=cfg.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=LLMClient._estimate_cost(cfg, tokens_in, tokens_out),
            latency_ms=latency,
            truncated=resp.choices[0].finish_reason == "length",
            raw=resp,
        )


class _AnthropicBackend:
    """Anthropic Claude via the anthropic SDK."""

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self._client = None
        if not setup_problem(cfg):
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key_of(cfg), base_url=base_url_of(cfg) or None)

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

        options: dict[str, Any] = {}
        if system_msg.strip():
            options["system"] = system_msg.strip()
        if cfg.temperature is not None:
            # Current SDK versions no longer have this as an argument
            options["extra_body"] = {"temperature": cfg.temperature}
        resp = self._client.messages.create(
            model=cfg.model, messages=user_msgs, max_tokens=cfg.max_tokens, timeout=timeout, **options,
        )
        latency = (time.time() - t0) * 1000
        content = "".join(b.text for b in resp.content if b.type == "text")  # skips thinking
        tokens_in = resp.usage.input_tokens if resp.usage else 0
        tokens_out = resp.usage.output_tokens if resp.usage else 0
        return LLMResponse(
            content=content,
            model=cfg.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=LLMClient._estimate_cost(cfg, tokens_in, tokens_out),
            latency_ms=latency,
            truncated=resp.stop_reason == "max_tokens",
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
        self._client = _gemini_client(cfg)
        if self._client is not None:
            from google.genai import types
            self._types = types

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
            temperature=cfg.temperature,  # None is left out of the request
            max_output_tokens=cfg.max_tokens,
            http_options=types.HttpOptions(timeout=int(timeout * 1000)),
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
            # Thinking is billed as output but counted separately
            tokens_out = (getattr(resp.usage_metadata, "candidates_token_count", 0) or 0) + (
                getattr(resp.usage_metadata, "thoughts_token_count", 0) or 0)
        reason = resp.candidates[0].finish_reason if resp.candidates else None
        return LLMResponse(
            content=content,
            model=cfg.model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=LLMClient._estimate_cost(cfg, tokens_in, tokens_out),
            latency_ms=latency,
            truncated=reason == types.FinishReason.MAX_TOKENS,
            raw=resp,
        )


# SDK used per provider; the others speak the OpenAI API
_BACKENDS = {"anthropic": _AnthropicBackend, "gemini": _GeminiBackend}


class LLMClient:
    """Multi-provider LLM client with retry and structured output support.

    Provider is determined by the `provider` field in ModelConfig.
    Supported: openai, anthropic, gemini, ollama, vllm, lmstudio, groq,
    together, openai-compat (any OpenAI-compatible endpoint).
    Falls back to mock mode if a tier is not set up; `setup_problem` says why.
    """

    def __init__(self, cheap: ModelConfig, strong: ModelConfig) -> None:
        self.cheap = cheap
        self.strong = strong
        self._backends: dict[tuple[str, str, str], Any] = {}
        self._init_backends()

    def _init_backends(self) -> None:
        for tier_cfg in (self.cheap, self.strong):
            backend_cls = _BACKENDS.get(tier_cfg.provider, _OpenAICompatBackend)
            self._backends[self._key(tier_cfg)] = backend_cls(tier_cfg)

    @staticmethod
    def _key(cfg: ModelConfig) -> tuple[str, str, str]:
        # Two tiers may use the same provider type on different servers
        return cfg.provider, cfg.base_url, cfg.api_key

    def _get_backend(self, cfg: ModelConfig) -> Any:
        return self._backends.get(self._key(cfg))

    def complete(
        self,
        messages: list[dict[str, str]],
        model_tier: str = "cheap",
        max_retries: int = 3,
        timeout: float = CALL_TIMEOUT,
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
            if "rate" in err_str or "timeout" in err_str or "timed out" in err_str or "overloaded" in err_str:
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
    def _estimate_cost(cfg: ModelConfig, tokens_in: int, tokens_out: int) -> float:
        """US dollars, from list prices per million tokens on 2026-12-27."""
        provider = PROVIDERS.get(cfg.provider)
        if provider and not provider.key_env:
            return 0.0  # runs on your own hardware
        rates = {
            "gpt-6-luna": (0.10, 0.50),
            "gpt-6.2-sol": (2.00, 10.00),
            "gpt-4o": (2.50, 10.00),
            "gpt-4o-mini": (0.15, 0.60),
            "gemini-3.5-flash-lite": (0.30, 2.50),
            "gemini-3.8-flash": (1.50, 7.50),  # from 2027-01-01, half that before
            "gemini-4-neon": (3.00, 15.00),
            "gemini-4-carbon": (4.00, 20.00),
            "openai/gpt-oss-20b": (0.17, 0.36),  # Groq
            "openai/gpt-oss-120b": (0.33, 0.71),
            "zai-org/GLM-5.3-Flash": (0.15, 0.50),  # Together
            "deepseek-ai/DeepSeek-V4.1-Flash": (0.30, 1.20),
        }
        # Unlisted models get a rough middle price
        in_rate, out_rate = rates.get(cfg.model, (1.00, 4.00))
        return (tokens_in * in_rate + tokens_out * out_rate) / 1_000_000


class EmbeddingClient:
    """Embedding API client for dense retrieval.

    Supports OpenAI, Google Gemini, and any OpenAI-compatible embedding
    endpoint (Ollama, vLLM, etc.). Falls back to deterministic mock
    embeddings if not set up. If a call fails, the text gets no embedding
    ([]) and keyword search covers it; `last_error` keeps the reason.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        self.cfg = cfg
        self.last_error = ""
        self._gemini_client = _gemini_client(cfg) if cfg.provider == "gemini" else None
        # Anthropic has no embeddings API
        self._client = None if cfg.provider in ("gemini", "anthropic") else _openai_client(cfg)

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
        except Exception as e:
            self.last_error = str(e)[:300]
            return []

    def _embed_gemini(self, text: str) -> list[float]:
        """Generate embeddings using the Google Gemini embed_content API."""
        try:
            resp = self._gemini_client.models.embed_content(
                model=self.cfg.model,
                contents=text,
            )
            return resp.embeddings[0].values
        except Exception as e:
            self.last_error = str(e)[:300]
            return []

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
