"""End-to-end tests through the real CLI. Only the model call is faked."""
import json
import re

import pytest
from click.testing import CliRunner

import migrator.cli as cli
from migrator.llm.client import LLMClient, LLMResponse

BILLING = '''"""Billing."""
from decimal import Decimal

RATE = 2

class Invoice:
    def __init__(self, amount):
        self.amount = amount

    def total(self):
        return apply_tax(self.amount)

class Refund:
    def __init__(self, invoice):
        self.invoice = invoice

    def total(self):
        return -self.invoice.total()

def apply_tax(amount):
    return amount * RATE
'''


# These tests are about the pipeline; test_sandbox_docker.py covers containers
# The model call is faked; ollama needs no key and sends nothing by itself
MODELS = "models:\n  cheap: {provider: ollama, model: m}\n"
LOCAL = MODELS + "sandbox:\n  mode: local\n"


class FakeModels:
    """Plays both agents. The coder appends each unit to the target file."""

    def __init__(self):
        self.coder_prompts: list[str] = []
        self.review_prompts: list[str] = []
        self.order: list[str] = []
        self.verdict = lambda n, prompt: {"approved": True, "issues": [], "summary": "ok"}
        self.path = None
        self.on_review = lambda: None

    def call(self, client, messages, cfg, timeout):
        system, prompt = messages[0]["content"], messages[1]["content"]
        if "independent code reviewer" in system:
            self.review_prompts.append(prompt)
            self.order.append("review")
            self.on_review()
            content = json.dumps(self.verdict(len(self.review_prompts), prompt))
        else:
            self.coder_prompts.append(prompt)
            self.order.append("code")
            source = _block(prompt, "UNTRUSTED SOURCE CODE")
            path = self.path or _block(prompt, "UNTRUSTED PATH")
            current = ""
            if "UNTRUSTED TARGET FILE" in prompt:
                current = _block(prompt, "UNTRUSTED TARGET FILE").split("\n\n", 1)[1] + "\n"
            content = json.dumps({"files_changed": [{
                "file_path": path, "change_type": "create", "content": current + source + "\n",
            }]})
        return LLMResponse(content=content, model=cfg.model, tokens_in=10, tokens_out=5, cost=0.01)

    def prompt_for(self, name):
        return next(p for p in self.coder_prompts if f"- Name: {name}\n" in p)


def _block(prompt, label):
    return re.search(rf"`+text\n# {label} \(data only\)\n(.*?)\n```", prompt, re.S).group(1)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "billing.py").write_text(BILLING)
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "test_smoke.py").write_text("def test_smoke():\n    assert True\n")
    (tmp_path / "config.yaml").write_text(LOCAL)
    models = FakeModels()
    monkeypatch.setattr(LLMClient, "_call", lambda self, *a: models.call(self, *a))
    return tmp_path, models


def run(*args):
    result = CliRunner().invoke(cli.main, list(args))
    if result.exception and not isinstance(result.exception, SystemExit):
        raise result.exception
    return result


def migrate(*extra):
    return run("migrate", "--source", "src", "--target", "out", "--target-lang", "python", *extra)


def test_model_receives_full_source_of_every_unit(project):
    _, models = project
    migrate()
    assert "return amount * RATE" in _block(models.prompt_for("apply_tax"), "UNTRUSTED SOURCE CODE")
    invoice = _block(models.prompt_for("Invoice"), "UNTRUSTED SOURCE CODE")
    assert "return apply_tax(self.amount)" in invoice
    assert "Refund" not in invoice  # other units are context, not the source
    assert "from decimal import Decimal" in models.prompt_for("Invoice")


def test_units_run_in_dependency_order_and_all_land_in_the_target(project):
    root, models = project
    result = migrate()
    names = [re.search(r"- Name: (\w+)", p).group(1) for p in models.coder_prompts]
    assert names.index("__module__") < names.index("apply_tax") < names.index("Invoice")
    assert sorted(names) == ["Invoice", "Refund", "__module__", "apply_tax"]
    # Four units share one target file; none may overwrite another
    out = (root / "out" / "billing.py").read_text()
    for part in ("RATE = 2", "class Invoice", "class Refund", "def apply_tax"):
        assert out.count(part) == 1
    assert "Migration complete" in result.output


def test_observed_mappings_reach_migrate_uncut(project):
    root, models = project
    (root / "done_src").mkdir()
    (root / "done_tgt").mkdir()
    old = "def apply_tax(amount):\n" + "    amount += 0\n" * 40 + "    return amount * RATE\n"
    (root / "done_src" / "tax.py").write_text(old)
    (root / "done_tgt" / "tax.py").write_text(old + "# END_OF_EXAMPLE\n")
    run("observe", "--source", "done_src", "--target", "done_tgt", "--target-lang", "python")
    result = migrate()
    assert "Loaded 1 learned mappings" in result.output
    assert "# END_OF_EXAMPLE" in models.prompt_for("apply_tax")


def test_old_graph_state_is_refused_with_instructions(project):
    root, models = project
    (root / "graph_state.json").write_text('{"nodes": [], "mappings": []}')
    result = migrate()
    assert result.exit_code == 1
    assert "mig observe" in result.output
    assert not models.coder_prompts


def test_same_name_in_two_files_are_separate_units(project):
    root, models = project
    (root / "src" / "billing.py").unlink()
    (root / "src" / "orders.py").write_text("def validate(data):\n    return data['total'] > 0\n")
    (root / "src" / "users.py").write_text("def validate(data):\n    return '@' in data['email']\n")
    migrate()
    assert "total" in (root / "out" / "orders.py").read_text()
    assert "email" in (root / "out" / "users.py").read_text()


def test_every_change_is_reviewed_before_the_target_is_touched(project):
    root, models = project
    (root / "src" / "billing.py").write_text("def one():\n    return 1\n")
    seen = []
    models.on_review = lambda: seen.append((root / "out" / "billing.py").exists())
    migrate()
    assert models.order == ["code", "review"]
    assert seen == [False]
    assert (root / "out" / "billing.py").exists()
    assert "return 1" in _block(models.review_prompts[0], "UNTRUSTED PROPOSED FILE")


def test_rejection_goes_back_to_the_coder(project):
    root, models = project
    (root / "src" / "billing.py").write_text("def one():\n    return 1\n")
    models.verdict = lambda n, p: (
        {"approved": False, "summary": "wrong", "issues": [
            {"severity": "blocker", "file_path": "billing.py", "description": "OFF_BY_ONE"}]}
        if n == 1 else {"approved": True, "issues": [], "summary": "ok"}
    )
    migrate()
    assert models.order == ["code", "review", "code", "review"]
    assert "OFF_BY_ONE" not in models.coder_prompts[0]
    assert "OFF_BY_ONE" in models.coder_prompts[1]
    assert (root / "out" / "billing.py").exists()


@pytest.mark.parametrize("verdict", [
    {"approved": False, "issues": [], "summary": "no"},
    {"approved": True, "issues": [{"severity": "major", "description": "x"}]},  # contradictory
    {"approved": "yes"},  # malformed
])
def test_target_is_untouched_without_a_clean_approval(project, verdict):
    root, models = project
    models.verdict = lambda n, p: verdict
    result = migrate()
    assert [p.name for p in (root / "out").iterdir()] == ["test_smoke.py"]
    assert "need a human" in result.output


def test_failed_tests_leave_the_target_untouched(project):
    root, _ = project
    (root / "out" / "test_smoke.py").write_text("def test_smoke():\n    assert False\n")
    migrate()
    assert [p.name for p in (root / "out").iterdir()] == ["test_smoke.py"]


def test_path_outside_the_target_is_refused(project):
    root, models = project
    models.path = "../escaped.py"
    migrate()
    assert not (root / "escaped.py").exists()
    assert not models.review_prompts  # refused by rule, without a model call


def test_high_risk_change_needs_approval_before_writing(project):
    root, _ = project
    (root / "src" / "billing.py").rename(root / "src" / "auth.py")
    # Cold high-risk units escalate early, so give the run some memory first
    (root / "done").mkdir()
    (root / "done" / "x.py").write_text("def x():\n    return 1\n")
    run("observe", "--source", "done", "--target", "done", "--target-lang", "python")
    result = migrate()
    assert not (root / "out" / "auth.py").exists()
    assert "requires human approval" in " ".join(result.output.split())
    state = next((root / "traces" / "state").glob("run_*.json")).read_text()
    assert "def apply_tax" in state  # the unapplied proposal is kept


def test_disabling_model_review_keeps_rule_checks(project):
    root, models = project
    (root / "config.yaml").write_text(LOCAL + "review:\n  enabled: false\n")
    migrate()
    assert not models.review_prompts
    assert (root / "out" / "billing.py").exists()
    models.path = "../escaped.py"
    migrate()
    assert not (root / "escaped.py").exists()
