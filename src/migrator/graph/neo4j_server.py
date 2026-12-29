"""Runs Neo4j in Docker for the code graph, reachable from this machine only."""
from __future__ import annotations

import os
import secrets
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from ..config import Neo4jConfig

IMAGE = "neo4j:5.26-community"
CONTAINER = "graph-rag-neo4j"
BROWSER_URL = "http://localhost:7474"


class Neo4jServerError(RuntimeError):
    """Neo4j could not be started or stopped."""


def password_file() -> Path:
    return Path(os.environ.get("MIG_HOME", Path.home() / ".graph-rag-migrator")) / "neo4j_password"


def connection(cfg: Neo4jConfig) -> Neo4jConfig:
    """The settings to connect with. No password in the config means the one
    `start` generated."""
    if cfg.password:
        return cfg
    path = password_file()
    return replace(cfg, password=path.read_text().strip() if path.exists() else "")


def _docker(*args: str, timeout: int = 60, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args], capture_output=True, text=True, timeout=timeout, env={**os.environ, **(env or {})},
        )
    except FileNotFoundError as e:
        raise Neo4jServerError("Docker is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise Neo4jServerError(f"Docker did not answer within {timeout} seconds") from e


def is_reachable(cfg: Neo4jConfig) -> bool:
    from .code_graph import connect
    driver, _ = connect(connection(cfg))
    if driver is None:
        return False
    driver.close()
    return True


def start(cfg: Neo4jConfig, wait_seconds: int = 90) -> None:
    """Start the container, creating it the first time, and wait until ready."""
    state = _docker("inspect", "-f", "{{.State.Running}}", CONTAINER)
    if state.returncode != 0:
        _create(cfg)
    elif state.stdout.strip() != "true":
        result = _docker("start", CONTAINER)
        if result.returncode != 0:
            raise Neo4jServerError(result.stderr.strip()[:500])
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if is_reachable(cfg):
            return
        time.sleep(1)
    raise Neo4jServerError(
        f"Neo4j started but could not be reached at {cfg.uri} with the saved password. "
        f"See `docker logs {CONTAINER}`"
    )


def _create(cfg: Neo4jConfig) -> None:
    if not connection(cfg).password:
        path = password_file()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_urlsafe(24))
    # The password goes in through the environment, not the process list
    result = _docker(
        "run", "-d", "--name", CONTAINER,
        "-p", "127.0.0.1:7474:7474", "-p", "127.0.0.1:7687:7687",
        "-v", f"{CONTAINER}:/data",
        "-e", "NEO4J_AUTH", "-e", "NEO4J_server_memory_heap_max__size=512m",
        "-e", "NEO4J_server_memory_pagecache_size=128m", "-e", "NEO4J_dbms_usage__report_enabled=false",
        IMAGE,
        timeout=600, env={"NEO4J_AUTH": f"{cfg.username}/{connection(cfg).password}"},
    )
    if result.returncode != 0:
        _docker("rm", "-f", CONTAINER)
        raise Neo4jServerError(f"Could not start Neo4j: {result.stderr.strip()[-500:]}")


def stop() -> None:
    """Stop the container. Its data is kept."""
    result = _docker("stop", "--time", "90", CONTAINER, timeout=120)
    if result.returncode != 0:
        raise Neo4jServerError(result.stderr.strip()[:500])
