"""Runs verification commands, in a locked-down container or on this machine."""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from ..config import SandboxConfig
from ..languages import Language

_OUTPUT_LIMIT = 200_000
# Local mode passes only these, so API keys do not reach model-written code
_SAFE_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT", "JAVA_HOME", "GOPATH", "VIRTUAL_ENV")
# Dependency folders are mounted read-only instead of being copied
DEPENDENCY_DIRS = ("node_modules", ".venv", "venv")


class SandboxError(RuntimeError):
    """The sandbox itself is unusable (as opposed to a check failing in it)."""


class CommandResult:
    def __init__(self, returncode: int, stdout: str, stderr: str, duration_ms: float) -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.duration_ms = duration_ms


def _execute(cmd: list[str], timeout: float, **kwargs) -> CommandResult:
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, **kwargs)
    return CommandResult(
        proc.returncode,
        proc.stdout.decode("utf-8", "replace"), proc.stderr.decode("utf-8", "replace"),
        (time.time() - t0) * 1000,
    )


def _timed_out(seconds: float) -> CommandResult:
    return CommandResult(124, "", f"Timed out after {seconds}s", seconds * 1000)


class LocalRunner:
    """Runs on this machine with the installed tools. NOT isolated: the code
    can read your files and use the network. For trusted code only."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config

    def check(self, language: Language) -> str:
        return "Off in config.yaml: new code runs directly on this machine, without isolation"

    def prepare(self, language: Language) -> None:
        pass

    def run(self, script: str, args: list[str], workdir: Path, target: Path) -> CommandResult:
        env = {k: os.environ[k] for k in _SAFE_ENV if k in os.environ}
        env.update(self.config.env_vars)
        try:
            return _execute(
                ["sh", "-c", script, "sh", *args], self.config.timeout_seconds, cwd=workdir, env=env,
            )
        except subprocess.TimeoutExpired:
            return _timed_out(self.config.timeout_seconds)


class DockerRunner:
    """Runs each command in a fresh container with no network, no host
    environment, no privileges, and only the staging copy mounted."""

    def __init__(self, config: SandboxConfig) -> None:
        self.config = config
        self._image = ""

    def check(self, language: Language) -> str:
        """Whether Docker works, without building anything."""
        if language.toolchain is None:
            raise SandboxError(f"{language.title} has no toolchain to verify code with.")
        self._docker(["version", "--format", "{{.Server.Version}}"], 30,
                     "Docker is not available. Start Docker, or set `sandbox.mode: local` "
                     "to run model-written code directly on this machine")
        return "Docker is running. New code is compiled and tested in a container without network access"

    def prepare(self, language: Language) -> None:
        """Make sure Docker works and the language's image exists. Building it
        needs the network; running it does not."""
        self.check(language)
        toolchain = language.toolchain
        assert toolchain is not None
        if toolchain.image:
            if _execute(["docker", "image", "inspect", toolchain.image], 30).returncode != 0:
                self._docker(["pull", toolchain.image], self.config.build_timeout_seconds,
                             f"Could not pull {toolchain.image}")
            self._image = toolchain.image
            return
        dockerfile = toolchain.dockerfile()
        digest = hashlib.sha256(dockerfile.encode()).hexdigest()[:12]
        self._image = f"graph-rag-migrator/{language.name}:{digest}"
        if _execute(["docker", "image", "inspect", self._image], 30).returncode == 0:
            return
        with tempfile.TemporaryDirectory(prefix="mig_image_") as context:
            (Path(context) / "Dockerfile").write_text(dockerfile)
            self._docker(["build", "-t", self._image, context], self.config.build_timeout_seconds,
                         f"Could not build the {language.title} image")

    def run(self, script: str, args: list[str], workdir: Path, target: Path) -> CommandResult:
        name = f"mig-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker", "run", "--rm", "--init", "--name", name,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--read-only", "--tmpfs", "/tmp:exec,mode=1777",
            "--memory", self.config.memory, "--memory-swap", self.config.memory,
            "--cpus", str(self.config.cpus), "--pids-limit", "512",
            "--volume", f"{workdir}:/work", "--workdir", "/work", "--env", "HOME=/tmp",
        ]
        if hasattr(os, "getuid"):
            cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
        if not self.config.network:
            cmd += ["--network", "none"]
        for dep in DEPENDENCY_DIRS:
            if (target / dep).is_dir():
                cmd += ["--volume", f"{target / dep}:/work/{dep}:ro"]
        for key, value in self.config.env_vars.items():
            cmd += ["--env", f"{key}={value}"]
        # Cap the output inside the container: it may print without end
        capped = (
            '(eval "$MIG_SCRIPT") >/tmp/.out 2>/tmp/.err; rc=$?; '
            f"head -c {_OUTPUT_LIMIT} /tmp/.out; head -c {_OUTPUT_LIMIT} /tmp/.err >&2; exit $rc"
        )
        cmd += ["--env", f"MIG_SCRIPT={script}", "--entrypoint", "sh", self._image, "-c", capped, "sh", *args]
        try:
            result = _execute(cmd, self.config.timeout_seconds)
        except subprocess.TimeoutExpired:
            _execute(["docker", "kill", name], 30)  # stopping the client leaves it running
            return _timed_out(self.config.timeout_seconds)
        if result.returncode == 125:  # docker itself failed, not the command
            raise SandboxError(f"Docker could not start the container: {result.stderr.strip()[:500]}")
        return result

    @staticmethod
    def _docker(args: list[str], timeout: float, problem: str) -> None:
        try:
            result = _execute(["docker", *args], timeout)
        except FileNotFoundError:
            raise SandboxError(f"{problem} (the `docker` command was not found).") from None
        except subprocess.TimeoutExpired:
            raise SandboxError(f"{problem} (no answer after {timeout}s).") from None
        if result.returncode != 0:
            raise SandboxError(f"{problem}:\n{result.stderr.strip()[-1500:]}")


def make_runner(config: SandboxConfig) -> DockerRunner | LocalRunner:
    return LocalRunner(config) if config.mode == "local" else DockerRunner(config)
