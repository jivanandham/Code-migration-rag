"""Sandboxed verifier: applies a patch to a copy of the target, then compiles
and tests it.

The commands come from the target language's toolchain and run in a container
by default (see `runner.py`). Tests are the source of truth, and the verifier
fails closed: code that could not be checked does not pass.
"""
from __future__ import annotations

import shutil
import tempfile
import uuid
from fnmatch import fnmatch
from pathlib import Path

from ..config import SandboxConfig
from ..contracts import Diff, PatchProposal, TestReport, TestResult, TestStatus
from ..languages import Language, all_languages, get_language
from .runner import DEPENDENCY_DIRS, CommandResult, SandboxError, make_runner
from .workspace import TargetWorkspace, apply_diffs

# A target can define its own tests, whatever the language
TEST_SCRIPT = "run_tests.sh"


class SandboxVerifier:
    """Applies patches to a throwaway copy of the target and verifies them there.

    The target itself is never modified; accepted patches are written by
    `TargetWorkspace.promote`."""

    def __init__(self, config: SandboxConfig, target_dir: str = "", target_language: str = "") -> None:
        self.config = config
        self.target_dir = Path(target_dir) if target_dir else Path(tempfile.mkdtemp(prefix="mig_sandbox_"))
        self.language = get_language(target_language) if target_language else None
        self.sandbox_id = uuid.uuid4().hex[:12]
        self.workspace = TargetWorkspace(self.target_dir)
        self.runner = make_runner(config)
        self._prepared: str | None = None
        self._staging: Path | None = None
        self._applied: list[Diff] = []

    def prepare(self) -> None:
        """Check up front that this target can be verified at all, and build
        the container image. Raises SandboxError with what to do about it."""
        self.check_target()
        self._prepare_runner(self.language)

    def check_target(self) -> None:
        assert self.language is not None
        if self.language.toolchain is None:
            raise SandboxError(
                f"{self.language.title} cannot be a target yet: there is no toolchain to verify it. "
                f"Add one under `languages: {self.language.name}:` in config.yaml."
            )
        if self.config.require_tests and not self._has_tests(self.workspace.root, self.language):
            wanted = ", ".join(self.language.toolchain.test_files) or "(none defined)"
            raise SandboxError(
                f"{self.target_dir} has no tests, so nothing could be verified. Add tests ({wanted}) or a "
                f"{TEST_SCRIPT}, or set `sandbox.require_tests: false` to accept changes that only compile."
            )

    def apply(self, proposal: PatchProposal) -> None:
        """Apply the proposal's file changes to a fresh copy of the target."""
        self.cleanup()
        self._staging = self.workspace.stage(link_dependencies=self.config.mode == "local")
        self._applied = proposal.files_changed
        apply_diffs(self._staging, proposal.files_changed)

    def run_tests(self) -> TestReport:
        """Compile and test the staged copy. Returns ground truth."""
        language = self.language or self._detect_language()
        results: list[TestResult] = []
        outputs: list[CommandResult] = []

        if language and language.toolchain and self._staging:
            self._prepare_runner(language)
            changed = [
                f"./{d.file_path}" for d in self._applied
                if d.change_type != "delete" and _is_language_file(d.file_path, language)
            ]
            if changed and language.toolchain.check:
                self._run(language.toolchain.check, changed, "compile", results, outputs)
            compiled = all(r.status == TestStatus.PASS for r in results)

            script = language.toolchain.test
            if (self._staging / TEST_SCRIPT).is_file():
                script = f"sh ./{TEST_SCRIPT}"
            if compiled and self._has_tests(self._staging, language) and script:
                self._run(script, [], "test_suite", results, outputs)
            elif compiled and self.config.require_tests:
                results.append(TestResult(
                    name="test_suite", status=TestStatus.FAIL,
                    message="The target has no tests, so the behaviour is unverified.",
                ))

        # Fail closed: if no check actually ran, the report MUST NOT pass
        verified = bool(outputs)
        stderr = [o.stderr for o in outputs if o.stderr]
        if not verified:
            stderr.append(
                "No verification commands were available for the changed files "
                "(unsupported language or nothing to check). Failing closed."
            )
        compile_ok = verified and all(r.status == TestStatus.PASS for r in results if r.name == "compile")
        return TestReport(
            passed=verified and all(r.status == TestStatus.PASS for r in results),
            verified=verified,
            compile_ok=compile_ok,
            typecheck_ok=compile_ok,
            tests=results,
            passed_count=sum(r.status == TestStatus.PASS for r in results),
            failed_count=sum(r.status == TestStatus.FAIL for r in results),
            stdout="\n".join(o.stdout for o in outputs if o.stdout),
            stderr="\n".join(stderr),
            duration_ms=sum(o.duration_ms for o in outputs),
            sandbox_id=self.sandbox_id,
        )

    def cleanup(self) -> None:
        """Delete the staging copy."""
        if self._staging is not None:
            shutil.rmtree(self._staging, ignore_errors=True)
            self._staging = None

    def _run(
        self, script: str, args: list[str], name: str,
        results: list[TestResult], outputs: list[CommandResult],
    ) -> None:
        assert self._staging is not None
        result = self.runner.run(script, args, self._staging, self.workspace.root)
        outputs.append(result)
        results.append(TestResult(
            name=name,
            status=TestStatus.PASS if result.returncode == 0 else TestStatus.FAIL,
            message=_failure_output(result),
            duration_ms=result.duration_ms,
        ))

    def _prepare_runner(self, language: Language) -> None:
        if self._prepared != language.name:
            self.runner.prepare(language)
            self._prepared = language.name

    def _detect_language(self) -> Language | None:
        """For callers that did not name the target language."""
        for diff in self._applied:
            for language in all_languages():
                if language.toolchain and _is_language_file(diff.file_path, language):
                    return language
        return None

    @staticmethod
    def _has_tests(root: Path, language: Language) -> bool:
        if (root / TEST_SCRIPT).is_file():
            return True
        patterns = language.toolchain.test_files if language.toolchain else ()
        for path in root.rglob("*"):
            relative = path.relative_to(root)
            if {*DEPENDENCY_DIRS, ".git", "vendor"} & set(relative.parts):
                continue
            if any(fnmatch(relative.as_posix(), p) or fnmatch(path.name, p) for p in patterns) and path.is_file():
                return True
        return False


def _is_language_file(file_path: str, language: Language) -> bool:
    return Path(file_path).suffix.lower() in {e.lower() for e in language.extensions}


def _failure_output(result: CommandResult, head: int = 1500, tail: int = 2500) -> str:
    """What a failed check printed. Both streams: some tools report errors on
    stdout, others on stderr. Long output keeps its start and end."""
    if result.returncode == 0:
        return ""
    text = "\n".join(s.strip() for s in (result.stderr, result.stdout) if s.strip())
    if len(text) > head + tail:
        text = f"{text[:head]}\n... [output cut] ...\n{text[-tail:]}"
    return text or f"Failed with exit code {result.returncode} and no output"
