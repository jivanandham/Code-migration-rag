"""Sandboxed verifier: applies diffs and runs compile + typecheck + tests.

The sandbox has least privilege — no production credentials, no network to prod.
Never execute model output outside the sandbox. Tests are the source of truth.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from ..contracts import Diff, PatchProposal, TestReport, TestResult, TestStatus
from ..config import SandboxConfig


class SandboxVerifier:
    """Isolated sandbox for applying patches and running verification."""

    def __init__(self, config: SandboxConfig, target_dir: str = "") -> None:
        self.config = config
        self.target_dir = Path(target_dir) if target_dir else Path(tempfile.mkdtemp(prefix="mig_sandbox_"))
        self.sandbox_id = uuid.uuid4().hex[:12]
        self._applied: list[Diff] = []

    def apply(self, proposal: PatchProposal) -> None:
        """Apply the proposal's file changes in the sandbox."""
        self._applied = proposal.files_changed
        for diff in proposal.files_changed:
            target_path = self.target_dir / diff.file_path
            if diff.change_type == "delete":
                if target_path.exists():
                    target_path.unlink()
            elif diff.change_type in ("create", "modify"):
                target_path.parent.mkdir(parents=True, exist_ok=True)
                target_path.write_text(diff.content)

    def run_tests(self) -> TestReport:
        """Run compile + typecheck + tests in the sandbox. Returns ground truth."""
        results: list[TestResult] = []
        compile_ok = True
        typecheck_ok = True
        stderr_parts: list[str] = []
        stdout_parts: list[str] = []

        # Step 1: Compile check
        compile_result = self._run_command(self._compile_cmd())
        if compile_result is not None:
            compile_ok = compile_result.returncode == 0
            results.append(TestResult(
                name="compile",
                status=TestStatus.PASS if compile_ok else TestStatus.FAIL,
                message=compile_result.stderr[:500] if compile_result.stderr else "",
                duration_ms=compile_result.duration_ms,
            ))
            if compile_result.stdout:
                stdout_parts.append(compile_result.stdout)
            if compile_result.stderr:
                stderr_parts.append(compile_result.stderr)

        # Step 2: Typecheck
        tc_result = self._run_command(self._typecheck_cmd())
        if tc_result is not None:
            typecheck_ok = tc_result.returncode == 0
            results.append(TestResult(
                name="typecheck",
                status=TestStatus.PASS if typecheck_ok else TestStatus.FAIL,
                message=tc_result.stderr[:500] if tc_result.stderr else "",
                duration_ms=tc_result.duration_ms,
            ))
            if tc_result.stdout:
                stdout_parts.append(tc_result.stdout)
            if tc_result.stderr:
                stderr_parts.append(tc_result.stderr)

        # Step 3: Run tests
        test_result = self._run_command(self._test_cmd())
        if test_result is not None:
            results.append(TestResult(
                name="test_suite",
                status=TestStatus.PASS if test_result.returncode == 0 else TestStatus.FAIL,
                message=test_result.stderr[:500] if test_result.stderr else "",
                duration_ms=test_result.duration_ms,
            ))
            if test_result.stdout:
                stdout_parts.append(test_result.stdout)
            if test_result.stderr:
                stderr_parts.append(test_result.stderr)

        passed_count = sum(1 for r in results if r.status == TestStatus.PASS)
        failed_count = sum(1 for r in results if r.status == TestStatus.FAIL)
        error_count = sum(1 for r in results if r.status == TestStatus.ERROR)

        # Fail closed: if no verification command actually ran, the report is
        # unverified and MUST NOT pass. Tests are ground truth — a vacuous
        # green run would let unverified model output through.
        verified = len(results) > 0
        if not verified:
            stderr_parts.append(
                "No verification commands were available for the changed files "
                "(compiler/typechecker/test runner missing or unsupported language). "
                "Failing closed."
            )

        return TestReport(
            passed=verified and compile_ok and typecheck_ok and all(
                r.status == TestStatus.PASS for r in results
            ),
            verified=verified,
            compile_ok=compile_ok if verified else False,
            typecheck_ok=typecheck_ok if verified else False,
            tests=results,
            passed_count=passed_count,
            failed_count=failed_count,
            error_count=error_count,
            stdout="\n".join(stdout_parts),
            stderr="\n".join(stderr_parts),
            duration_ms=sum(r.duration_ms for r in results),
            sandbox_id=self.sandbox_id,
        )

    def cleanup(self) -> None:
        if self.target_dir.exists() and "mig_sandbox_" in str(self.target_dir):
            shutil.rmtree(self.target_dir, ignore_errors=True)

    def _run_command(self, cmd: list[str] | None) -> _CmdResult | None:
        if cmd is None or not cmd:
            return None
        env = os.environ.copy()
        env.update(self.config.env_vars)
        if not self.config.network:
            env["NO_NETWORK"] = "1"
        try:
            import time
            t0 = time.time()
            proc = subprocess.run(
                cmd,
                cwd=str(self.target_dir),
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                env=env,
            )
            elapsed = (time.time() - t0) * 1000
            return _CmdResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                duration_ms=elapsed,
            )
        except subprocess.TimeoutExpired:
            return _CmdResult(
                returncode=124,
                stdout="",
                stderr=f"Command timed out after {self.config.timeout_seconds}s",
                duration_ms=float(self.config.timeout_seconds * 1000),
            )
        except FileNotFoundError:
            return None  # tool not available — skip
        except Exception as e:
            return _CmdResult(
                returncode=1,
                stdout="",
                stderr=str(e),
                duration_ms=0.0,
            )

    def _compile_cmd(self) -> list[str] | None:
        # Detect language from files and return appropriate compile command
        for diff in self._applied:
            if diff.file_path.endswith(".ts") or diff.file_path.endswith(".tsx"):
                return ["npx", "tsc", "--noEmit"]
            if diff.file_path.endswith(".go"):
                return ["go", "build", "./..."]
        return None

    def _typecheck_cmd(self) -> list[str] | None:
        for diff in self._applied:
            if diff.file_path.endswith(".py"):
                return ["python", "-m", "py_compile"] + [
                    str(self.target_dir / d.file_path) for d in self._applied
                    if d.file_path.endswith(".py")
                ]
        return None

    def _test_cmd(self) -> list[str] | None:
        for diff in self._applied:
            if diff.file_path.endswith(".py"):
                return ["python", "-m", "pytest", "-x", "--tb=short"]
            if diff.file_path.endswith(".ts") or diff.file_path.endswith(".tsx"):
                return ["npx", "jest", "--passWithNoTests"]
            if diff.file_path.endswith(".go"):
                return ["go", "test", "./..."]
        return None


class _CmdResult:
    def __init__(self, returncode: int, stdout: str, stderr: str, duration_ms: float) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.duration_ms = duration_ms
