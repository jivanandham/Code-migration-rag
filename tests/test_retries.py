"""What the Coder learns from a failed attempt, and what a bad reply costs."""
import json

import pytest
from .test_cli_migrate import migrate, project  # noqa: F401  (fixture)

from migrator.agents.code_reviewer import CodeReviewer
from migrator.agents.coder import Coder
from migrator.contracts import Diff, PatchProposal, RetrievedContext, ReviewStatus, SymbolRef
from migrator.config import ModelConfig, SandboxConfig
from migrator.llm.client import LLMClient, LLMError, LLMResponse, MalformedOutputError, parse_json_object
from migrator.sandbox.runner import CommandResult
from migrator.sandbox.verifier import SandboxVerifier, _failure_output


def reply(text):
    return LLMResponse(content=text, model="m", tokens_in=10, tokens_out=5, cost=0.01)


@pytest.mark.parametrize("text", [
    '{"a": "x"}',
    'Sure! Here it is:\n```json\n{"a": "x"}\n```\nDone.',
    'Using {braces} as asked: {"a": "x"}',
])
def test_json_is_found_inside_a_reply(text):
    assert parse_json_object(reply(text)) == {"a": "x"}


def test_code_fences_inside_the_content_do_not_cut_it():
    content = "Usage:\n```\nrun()\n```\n"
    text = "```json\n" + json.dumps({"content": content}) + "\n```"
    assert parse_json_object(reply(text)) == {"content": content}


@pytest.mark.parametrize("text", [
    "", "no json", "```json\n{bad}\n```", "[1, 2]",
    # cut off: must not fall back to the complete object nested inside
    '{"rationale": "a long enough explanation of it", "files_changed": [{"file_path": "a.py"}, {"file_pa',
])
def test_unusable_replies_raise_one_error_type_and_keep_the_response(text):
    with pytest.raises(MalformedOutputError) as e:
        parse_json_object(reply(text))
    assert e.value.response.cost == 0.01


def test_pytest_failure_reaches_the_coder(tmp_path):
    verifier = SandboxVerifier(SandboxConfig(mode="local"), str(tmp_path))
    verifier.apply(PatchProposal(unit=SymbolRef(name="f", kind="function", file_path="f.py"), files_changed=[
        Diff(file_path="test_f.py", change_type="create", content="def test_f():\n    assert 1 == 2, 'DIAGNOSTIC'\n"),
    ]))
    report = verifier.run_tests()
    verifier.cleanup()
    assert "DIAGNOSTIC" in Coder._render_failure(report)


def test_failure_output_keeps_both_streams_and_both_ends():
    text = _failure_output(CommandResult(1, "FIRST" + "x" * 9000 + "LAST", "ERR", 0))
    assert "ERR" in text and "FIRST" in text and "LAST" in text and len(text) < 4100
    assert _failure_output(CommandResult(0, "noise", "warning", 0)) == ""


def scripted(monkeypatch, models, *coder_replies):
    """Replace the first coder replies; later calls behave normally."""
    pending = list(coder_replies)

    def call(client, messages, cfg, timeout):
        if pending and "independent code reviewer" not in messages[0]["content"]:
            models.coder_prompts.append(messages[1]["content"])
            item = pending.pop(0)
            if isinstance(item, Exception):
                raise item
            return reply(item)
        return models.call(client, messages, cfg, timeout)

    monkeypatch.setattr(LLMClient, "_call", call)


@pytest.mark.parametrize("bad", [
    "Sorry, no.", "```json\n{bad}\n```", '{"files_changed": null}', '{"files_changed": ["a.py"]}',
    '{"files_changed": [{"file_path": "a.py", "content": null}]}',
])
def test_bad_reply_is_retried_with_an_explanation(project, monkeypatch, bad):  # noqa: F811
    root, models = project
    (root / "src" / "billing.py").write_text("def one():\n    return 1\n")
    scripted(monkeypatch, models, bad)
    result = migrate()
    assert len(models.coder_prompts) == 2
    assert "previous reply could not be used" in models.coder_prompts[1]
    assert (root / "out" / "billing.py").exists()
    assert "0.03" in result.output  # the bad reply is charged: 2 coder + 1 review


def test_unit_with_only_bad_replies_does_not_stop_the_run(project, monkeypatch):  # noqa: F811
    root, models = project
    (root / "src" / "billing.py").write_text("def one():\n    return 1\n")
    (root / "src" / "other.py").write_text("def two():\n    return 2\n")
    scripted(monkeypatch, models, "no", "no", "no")
    result = migrate()
    assert "unusable model reply" in " ".join(result.output.split())
    assert not (root / "out" / "billing.py").exists()
    assert (root / "out" / "other.py").exists()


def test_failed_model_call_escalates_only_that_unit(project, monkeypatch):  # noqa: F811
    root, models = project
    (root / "src" / "billing.py").write_text("def one():\n    return 1\n")
    (root / "src" / "other.py").write_text("def two():\n    return 2\n")
    scripted(monkeypatch, models, LLMError("401 invalid key"))
    result = migrate()
    assert "401 invalid key" in result.output
    assert (root / "out" / "other.py").exists()


def test_test_output_drives_the_retry(project, monkeypatch):  # noqa: F811
    root, models = project
    (root / "src" / "billing.py").write_text("def one():\n    return 1\n")
    (root / "out" / "test_smoke.py").write_text(
        "import billing\ndef test_one():\n    assert billing.one() == 1, 'WRONG_VALUE'\n")
    scripted(monkeypatch, models, json.dumps({"files_changed": [
        {"file_path": "billing.py", "change_type": "create", "content": "def one():\n    return 7\n"}]}))
    migrate()
    assert "WRONG_VALUE" in models.coder_prompts[1]
    assert "return 1" in (root / "out" / "billing.py").read_text()


def test_unusable_verdicts_are_charged():
    llm = LLMClient(ModelConfig(), ModelConfig())
    llm._call = lambda *a: reply("not json")
    unit = SymbolRef(name="f", kind="function", file_path="f.py")
    review = CodeReviewer(llm).review(unit, RetrievedContext(unit=unit), PatchProposal(
        unit=unit, files_changed=[Diff(file_path="f.ts", change_type="create", content="x")]))
    assert review.status == ReviewStatus.ERROR
    assert review.cost == pytest.approx(0.02)
