"""Runs the real toolchains in Docker.

Off by default: the images are large. Choose with MIG_DOCKER_TESTS=all, or a
comma-separated list such as MIG_DOCKER_TESTS=python,cobol."""
import os
import socket
import subprocess

import pytest

from migrator.agents.executor import Executor
from migrator.config import SandboxConfig
from migrator.contracts import Diff, PatchProposal, SymbolRef
from migrator.languages import all_languages
from migrator.sandbox.verifier import SandboxVerifier

from .toolchain_samples import SAMPLES, broken, wrong

WANTED = os.environ.get("MIG_DOCKER_TESTS", "")
TARGETS = [lang.name for lang in all_languages() if lang.toolchain]
needs_docker = pytest.mark.skipif(not WANTED, reason="set MIG_DOCKER_TESTS to run")


def test_every_target_language_has_a_sample():
    assert set(TARGETS) == set(SAMPLES)


def verify(root, language, code):
    file_path, _, others = SAMPLES[language]
    for name, text in others.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    verifier = SandboxVerifier(SandboxConfig(), str(root), language)
    verifier.prepare()
    return Executor(verifier).execute(PatchProposal(
        unit=SymbolRef(name="inc", kind="function", file_path="x"),
        files_changed=[Diff(file_path=file_path, change_type="create", content=code)],
    ))


@needs_docker
@pytest.mark.parametrize("language", TARGETS)
def test_toolchain_accepts_good_code_and_rejects_bad(tmp_path, language):
    if WANTED != "all" and language not in WANTED.split(","):
        pytest.skip("not selected")
    good = verify(tmp_path, language, SAMPLES[language][1])
    assert good.passed, good.model_dump_json(indent=1)
    assert [t.name for t in good.tests] == ["compile", "test_suite"]

    bad = verify(tmp_path, language, broken(language))
    assert not bad.passed and not bad.compile_ok, bad.model_dump_json(indent=1)
    assert bad.tests[0].message

    off = verify(tmp_path, language, wrong(language))
    assert off.compile_ok, off.model_dump_json(indent=1)
    assert not off.passed


PROBE = '''
import os, socket
def test_probe():
    assert "CANARY_API_KEY" not in os.environ
    assert os.environ["GIVEN"] == "yes"
    assert not os.path.exists({home!r})
    assert os.getuid() != 0
    for host, port in (("host.docker.internal", {port}), ("1.1.1.1", 443)):
        try:
            socket.create_connection((host, port), 2)
        except OSError:
            continue
        raise AssertionError("network reachable: " + host)
    try:
        open("/usr/x", "w")
    except OSError:
        pass
    else:
        raise AssertionError("root filesystem is writable")
'''


@needs_docker
def test_container_has_no_secrets_network_or_host_files(tmp_path, monkeypatch):
    monkeypatch.setenv("CANARY_API_KEY", "secret")
    (tmp_path / "test_probe.py").write_text("")
    with socket.socket() as server:
        server.bind(("0.0.0.0", 0))
        server.listen()
        verifier = SandboxVerifier(SandboxConfig(env_vars={"GIVEN": "yes"}), str(tmp_path), "python")
        report = Executor(verifier).execute(PatchProposal(
            unit=SymbolRef(name="p", kind="function", file_path="x"),
            files_changed=[Diff(file_path="test_probe.py", change_type="create",
                                content=PROBE.format(home=os.path.expanduser("~"), port=server.getsockname()[1]))]))
    assert report.passed, report.stdout


@needs_docker
def test_runaway_code_is_stopped_and_its_container_removed(tmp_path):
    config = SandboxConfig(timeout_seconds=5)
    (tmp_path / "test_loop.py").write_text("")
    verifier = SandboxVerifier(config, str(tmp_path), "python")
    before = subprocess.run(["docker", "ps", "-q", "--filter", "name=mig-"], capture_output=True, text=True).stdout
    report = Executor(verifier).execute(PatchProposal(
        unit=SymbolRef(name="p", kind="function", file_path="x"),
        files_changed=[Diff(file_path="test_loop.py", change_type="create", content="while True: pass\n")]))
    assert not report.passed
    assert "Timed out" in report.stderr
    after = subprocess.run(["docker", "ps", "-q", "--filter", "name=mig-"], capture_output=True, text=True).stdout
    assert after == before


@needs_docker
def test_cobol_to_java_through_the_cli(tmp_path, monkeypatch):
    if WANTED != "all" and "java" not in WANTED.split(","):
        pytest.skip("not selected")
    import json

    from migrator.llm.client import LLMClient, LLMResponse

    from .test_cli_migrate import MODELS, run

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(MODELS)
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "INC.CBL").write_text(SAMPLES["cobol"][1])
    (tmp_path / "new").mkdir()
    (tmp_path / "new" / "IncTest.java").write_text(SAMPLES["java"][2]["IncTest.java"])
    prompts = []

    def model(client, messages, cfg, timeout):
        prompts.append(messages)
        if "independent code reviewer" in messages[0]["content"]:
            reply = {"approved": True}
        else:  # wrong value first, then right
            code = wrong("java") if len(prompts) == 1 else SAMPLES["java"][1]
            reply = {"files_changed": [{"file_path": "Inc.java", "change_type": "create", "content": code}]}
        return LLMResponse(content=json.dumps(reply), model="m")

    monkeypatch.setattr(LLMClient, "_call", model)
    result = run("migrate", "--source", "old", "--target", "new", "--lang", "COBOL", "--target-lang", "java")
    assert "Migration complete" in result.output, result.output
    assert "COMPUTE X = X + 1" in prompts[0][1]["content"]
    assert "expected: <2> but was: <6>" in prompts[2][1]["content"]  # JUnit's message reached the retry
    assert (tmp_path / "new" / "Inc.java").read_text() == SAMPLES["java"][1]
