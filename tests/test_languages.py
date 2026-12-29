"""Tests for the language table, file splitting and old source files."""
import re

import pytest

from migrator import languages
from migrator.agents.coder import Coder, suggest_target_path
from migrator.analyzer import CodeAnalyzer
from migrator.config import Config, SandboxConfig
from migrator.languages import LanguageError, all_languages, get_language, register_custom
from migrator.sandbox.runner import DockerRunner, SandboxError
from migrator.sandbox.verifier import SandboxVerifier

from .test_cli_migrate import MODELS, migrate, project, run  # noqa: F401  (fixture)

SPLIT = {
    "c": '#include <stdio.h>\n#define MAX 3\n/* adds */\nstatic int add(int a, int b)\n{\n  return a + b;\n}\nstruct node { int v; };\nint main(void) { return add(1, MAX); }\n',
    "cpp": '#include <vector>\ntemplate <typename T> T id(T x) { return x; }\nclass Box { public: int f(); };\nint Box::f() { return id(1); }\n',
    "java": 'package p;\nimport java.util.*;\n/** doc */\n@Deprecated\npublic class Box { int f() { return 1; } }\ninterface Shape { void g(); }\n',
    "kotlin": 'package p\nimport java.util.*\nval rate = 1\nfun calc(x: Int): Int = x + rate\ndata class Box(val a: Int)\n',
    "scala": 'package p\nimport scala.util._\nobject Main { def f = 1 }\ncase class Box(a: Int)\n',
    "swift": 'import Foundation\nlet rate = 1\nfunc calc(_ x: Int) -> Int { return x + rate }\nstruct Box { var a = 1 }\n',
    "go": 'package m\n\nimport "fmt"\n\nconst K = 1\n\ntype Box struct{ a int }\n\n// Calc does\nfunc Calc() int { return K }\n\nfunc (b *Box) Show() { fmt.Println(Calc()) }\n',
    "rust": 'use std::fmt;\nconst K: i32 = 1;\n#[derive(Debug)]\nstruct Box1 { a: i32 }\nimpl Box1 { fn g(&self) -> i32 { calc() } }\nfn calc() -> i32 { K }\n',
    "ruby": 'require "set"\nclass Box < Base\n  def f; top(1); end\nend\ndef top(x)\n  x\nend\nputs top(1)\n',
    "php": '<?php\nnamespace App;\nuse Foo\\Bar;\nfunction calc(int $x): int { return $x; }\nclass Box extends Bar { public function g() { return calc(1); } }\n',
    "lua": 'local M = {}\nlocal function helper(x) return x end\nfunction M.go(x) return helper(x) end\nreturn M\n',
    "fortran": 'module shapes\ncontains\n  integer function area(x)\n    integer :: x\n    area = x\n  end function\nend module\nsubroutine show(a)\n  use shapes\n  real :: a\nend subroutine\n',
    "objectivec": '#import <Foundation/Foundation.h>\n@interface Box : NSObject\n- (int)f;\n@end\n@implementation Box\n- (int)f { return 1; }\n@end\nint main() { return 0; }\n',
}


def analyze(root, lang):
    analyzer = CodeAnalyzer(lang)
    symbols, relations = analyzer.analyze_directory(root)
    return analyzer, symbols, relations


@pytest.mark.parametrize("lang", SPLIT)
def test_files_are_split_without_losing_code(tmp_path, lang):
    code = SPLIT[lang]
    name = "a" + get_language(lang).extensions[0]
    (tmp_path / name).write_text(code)
    analyzer, units, _ = analyze(tmp_path, lang)
    assert len(units) >= 2
    kept = analyzer.file_imports[name] + "".join(u.code for u in units)
    assert not [w for w in re.findall(r"\w+", code) if w not in kept]
    # Each unit is a verbatim piece of the file, never a detached body
    for u in units:
        if u.kind != "module":
            assert u.code in code and u.name.split(".")[-1] in u.code.split("{")[0]


def test_every_split_language_is_covered():
    assert set(SPLIT) == {lang.name for lang in all_languages() if lang.grammar} - {"csharp"}


@pytest.mark.parametrize("lang", [lang.name for lang in all_languages()])
def test_any_language_can_be_a_source(tmp_path, lang):
    """Unparseable text in every extension still becomes complete units."""
    spec = get_language(lang)
    text = "PROGRAM ((( SOME-CODE 'x\n  value ]\n"
    (tmp_path / f"SAMPLE{spec.extensions[0].upper()}").write_text(text)
    _, units, _ = analyze(tmp_path, lang)
    assert "SOME-CODE" in "".join(u.code for u in CodeAnalyzer.migration_units(units))


def test_cobol_programs_are_ordered_by_call_and_copybook(tmp_path):
    (tmp_path / "PAYROLL.CBL").write_text("       COPY EMPREC.\n           CALL 'TAXCALC' USING X.\n")
    (tmp_path / "TAXCALC.cbl").write_text("       PROGRAM-ID. TAXCALC.\n")
    (tmp_path / "emprec.cpy").write_text("       01 EMP PIC X.\n")
    _, _, relations = analyze(tmp_path, "cobol")
    assert {(s.split(".")[0], t.split(".")[0]) for s, _, t in relations} == {
        ("PAYROLL", "TAXCALC"), ("PAYROLL", "emprec")}


def test_old_encodings_are_read(tmp_path):
    (tmp_path / "A.CBL").write_bytes("      * Gebühr\r\n       X.\r\n\x1a".encode("cp1252"))
    _, units, _ = analyze(tmp_path, "cobol")
    assert units[0].code == "      * Gebühr\n       X.\n"


def test_names_and_paths():
    assert get_language("C++").name == "cpp"
    assert get_language("F77").name == "fortran"
    assert suggest_target_path("src/PAYROLL.CBL", "java") == "src/PAYROLL.java"
    with pytest.raises(LanguageError, match="mig languages"):
        get_language("nope")
    prompt = Coder(None, None, "cobol", "java")._system_prompt()
    assert "Translate COBOL code to Java" in prompt and "exact decimals" in prompt


@pytest.fixture
def custom():
    yield
    languages.reset()


def test_config_can_add_a_language_and_a_toolchain(custom):
    register_custom(Config.from_dict({"languages": {
        "mylang": {"extensions": [".my"], "image": "x:1", "check": "chk", "test_files": ["t.my"]},
        "rexx": {"apt": ["regina-rexx"], "check": "true"},
    }}).languages)
    assert get_language("mylang").toolchain.image == "x:1"
    assert "regina-rexx" in get_language("rexx").toolchain.dockerfile()
    assert get_language("rexx").extensions[0] == ".rexx"
    for bad in ({"new": {}}, {"rexx": {"tset": "x"}}, {"rexx": {"apt": "x"}}):
        with pytest.raises(LanguageError):
            register_custom(bad)


def test_languages_command_lists_old_and_new():
    result = run("languages")
    assert "cobol" in result.output and "typescript" in result.output


def test_unusable_targets_are_refused_before_any_model_call(project, monkeypatch):  # noqa: F811
    root, models = project
    result = migrate("--target-lang", "rexx")
    assert result.exit_code == 1 and "no toolchain" in " ".join(result.output.split())
    (root / "out" / "test_smoke.py").unlink()
    result = migrate()
    assert result.exit_code == 1 and "has no tests" in " ".join(result.output.split())
    (root / "out" / "test_smoke.py").write_text("")
    (root / "config.yaml").write_text(MODELS + "sandbox:\n  mode: docker\n")
    monkeypatch.setenv("PATH", "/nonexistent")
    result = migrate()
    assert result.exit_code == 1 and "Docker is not available" in " ".join(result.output.split())
    assert not models.coder_prompts


def test_tests_can_be_made_optional(tmp_path):
    from migrator.contracts import Diff, PatchProposal, SymbolRef
    for required in (True, False):
        verifier = SandboxVerifier(SandboxConfig(mode="local", require_tests=required), str(tmp_path), "python")
        verifier.apply(PatchProposal(unit=SymbolRef(name="f", kind="function", file_path="f"), files_changed=[
            Diff(file_path="ok.py", change_type="create", content="x = 1\n")]))
        assert verifier.run_tests().passed is not required
        verifier.cleanup()


def test_docker_is_the_default_and_config_is_validated():
    assert isinstance(SandboxVerifier(Config().sandbox).runner, DockerRunner)
    with pytest.raises(ValueError):
        SandboxConfig(mode="none")


def test_local_mode_does_not_pass_secrets(tmp_path, monkeypatch):
    from migrator.sandbox.runner import LocalRunner
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    result = LocalRunner(SandboxConfig(mode="local")).run("env", [], tmp_path, tmp_path)
    assert "PATH=" in result.stdout and "secret" not in result.stdout
