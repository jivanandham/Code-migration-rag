"""What each provider is sent, and where. The real SDKs talk to a local server."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

from migrator.config import Config, ModelConfig
from migrator.llm.client import (
    PROVIDERS, EmbeddingClient, LLMClient, MalformedOutputError, destination, setup_problem,
)
from migrator.retrieval.hybrid import DenseIndex

from .test_cli_migrate import migrate, project, run  # noqa: F401  (fixture)

KEYS = [k for p in PROVIDERS.values() for k in p.key_env]
MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in [*KEYS, *(p.base_url_env for p in PROVIDERS.values() if p.base_url_env)]:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def server():
    """Answers like OpenAI, Gemini or Claude and records every request."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        finish_reason = "stop"
        refuses_format = False

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, dict(self.headers), body))
            if "embeddings" in self.path:
                reply = {"object": "list", "model": "m", "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
                         "usage": {"prompt_tokens": 1, "total_tokens": 1}}
            elif "generateContent" in self.path:
                reply = {"candidates": [{"content": {"role": "model", "parts": [{"text": '{"a": 1}'}]}, "finishReason": "STOP"}],
                         "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 900}}
            elif "messages" in self.path:
                reply = {"id": "x", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn", "stop_sequence": None,
                         "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "text", "text": '{"a": 1}'}],
                         "usage": {"input_tokens": 1, "output_tokens": 1}}
            else:
                text = "" if self.finish_reason == "length" else '{"a": 1}'
                reply = {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                         "choices": [{"index": 0, "finish_reason": self.finish_reason, "message": {"role": "assistant", "content": text}}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            refuse = self.refuses_format and "response_format" in body
            data = json.dumps({"error": {"message": "unknown format"}} if refuse else reply).encode()
            self.send_response(400 if refuse else 200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", requests, Handler
    httpd.shutdown()
    httpd.server_close()


def client(**kw):
    cfg = ModelConfig(**kw)
    return LLMClient(cfg, cfg)


@pytest.mark.parametrize("provider,path", [
    ("openai", "/chat/completions"), ("ollama", "/chat/completions"),
    ("gemini", "generateContent"), ("anthropic", "/v1/messages"),
])
def test_temperature_is_only_sent_when_set(server, provider, path):
    url, requests, _ = server
    for temperature in (None, 0.0):
        result = client(provider=provider, model="m", api_key="k", base_url=url, temperature=temperature).complete_json(MESSAGES)
        assert result == {"a": 1}
        sent_path, _, body = requests[-1]
        assert path in sent_path
        assert ("temperature" in {**body, **body.get("generationConfig", {})}) is (temperature is not None)


def test_local_servers_are_told_to_return_valid_json(server):
    url, requests, handler = server
    for provider in ("ollama", "lmstudio", "vllm"):
        assert client(provider=provider, model="m", base_url=url).complete_json(MESSAGES) == {"a": 1}
        assert requests[-1][2]["response_format"]["type"] == "json_schema"
    for provider in ("openai", "openai-compat", "groq"):
        client(provider=provider, model="m", api_key="k", base_url=url).complete_json(MESSAGES)
        assert "response_format" not in requests[-1][2]
    handler.refuses_format = True
    assert client(provider="ollama", model="m", base_url=url).complete_json(MESSAGES) == {"a": 1}


def test_openai_gets_the_limit_its_reasoning_models_accept(monkeypatch):
    for url, name in (("", "max_completion_tokens"), ("http://localhost:1/v1", "max_tokens")):
        llm, sent = client(api_key="k", base_url=url), {}
        create = llm._get_backend(llm.cheap)._client.chat.completions

        def fake(**kw):
            sent.update(kw)
            raise RuntimeError("stop")

        monkeypatch.setattr(create, "create", fake)
        with pytest.raises(Exception, match="stop"):
            llm.complete(MESSAGES)
        assert {k for k in sent if k.startswith("max")} == {name}


def test_one_providers_key_is_never_sent_to_another(server, monkeypatch):
    url, requests, _ = server
    for name in KEYS:
        monkeypatch.setenv(name, f"secret-{name}")
    for provider in ("ollama", "vllm", "lmstudio", "openai-compat"):
        client(provider=provider, model="m", base_url=url).complete(MESSAGES)
        EmbeddingClient(ModelConfig(provider=provider, model="m", base_url=url)).embed("x")
    assert len(requests) == 8
    assert "secret" not in str([headers for _, headers, _ in requests])
    monkeypatch.delenv("GROQ_API_KEY")
    assert "GROQ_API_KEY" in setup_problem(ModelConfig(provider="groq"))
    assert not client(provider="groq")._get_backend(ModelConfig(provider="groq")).available


def test_nothing_but_openai_defaults_to_openai(monkeypatch):
    for name in KEYS:
        monkeypatch.setenv(name, "k")
    for provider in [*PROVIDERS, "typo"]:
        cfg = ModelConfig(provider=provider, model="m")
        clients = [client(provider=provider, model="m")._get_backend(cfg)._client, EmbeddingClient(cfg)._client]
        for c in clients:
            if c is not None and hasattr(c, "chat"):
                assert ("api.openai.com" in str(c.base_url)) is (provider == "openai"), provider
                assert destination(cfg) in str(c.base_url)
    assert "base_url" in setup_problem(ModelConfig(provider="openai-compat"))
    assert "unknown provider" in setup_problem(ModelConfig(provider="typo"))


def test_two_tiers_can_use_two_servers_of_one_kind():
    a, b = (ModelConfig(provider="vllm", model="m", base_url=f"http://{h}:1/v1") for h in "ab")
    llm = LLMClient(a, b)
    assert "//a:" in str(llm._get_backend(a)._client.base_url)
    assert "//b:" in str(llm._get_backend(b)._client.base_url)


def test_left_out_tiers_do_not_fall_back_to_openai():
    def models(**tiers):
        return Config.from_dict({"models": tiers}).models
    local = {"provider": "ollama", "model": "m"}
    m = models(cheap=local)
    assert (m.cheap.provider, m.strong.provider, m.embedding.provider) == ("ollama", "ollama", "none")
    assert models(strong=local).cheap.provider == "ollama"
    assert models(cheap={"provider": "openai", "base_url": "http://localhost:1/v1"}).embedding.provider == "none"
    assert models(cheap={"provider": "openai"}).embedding.provider == "openai"


def test_a_reply_cut_off_by_reasoning_says_so(server):
    url, _, handler = server
    handler.finish_reason = "length"
    with pytest.raises(MalformedOutputError, match="max_tokens"):
        client(provider="ollama", model="m", base_url=url).complete_json(MESSAGES)


def test_cost_counts_thinking_and_local_models_are_free(server):
    url, _, _ = server
    reply = client(provider="gemini", model="gemini-3.5-flash-lite", api_key="k", base_url=url).complete(MESSAGES)
    assert reply.cost == pytest.approx(0.0003 + 0.0025)
    assert LLMClient._estimate_cost(ModelConfig(provider="ollama", model="any"), 1000, 1000) == 0


def test_failed_embedding_is_reported_not_faked():
    embedder = EmbeddingClient(ModelConfig(provider="ollama", model="m", base_url="http://127.0.0.1:9/v1"))
    embedder._client = embedder._client.with_options(max_retries=0)
    assert embedder.embed("x") == [] and embedder.last_error
    index = DenseIndex()
    for i, vec in enumerate(([], [1.0, 0.0], [1.0, 0.0, 0.0])):
        index.add(vec, i)
    assert [i for i, _ in index.search([1.0, 0.0])] == [1]
    assert index.search([]) == index.search([1.0] * 5) == []


def test_cli_stops_without_a_key_and_says_where_code_goes(project):  # noqa: F811
    root, models = project
    assert "localhost:11434" in migrate().output
    models.coder_prompts.clear()
    (root / "config.yaml").write_text("sandbox:\n  mode: local\n")
    result = migrate()
    assert result.exit_code == 1 and "OPENAI_API_KEY" in result.output
    assert not models.coder_prompts


def test_every_example_in_config_yaml_loads():
    text = Path("config.yaml").read_text()
    examples = re.findall(r"^# models:\n(?:#   .*\n)+", text, re.M)
    blocks = [text, *(re.sub(r"^# ", "", e, flags=re.M) for e in examples)]
    assert len(blocks) == 7
    for block in blocks:
        m = Config.from_dict(yaml.safe_load(block)).models
        for cfg in (m.cheap, m.strong):
            assert "key" in (setup_problem(cfg) or "key")
