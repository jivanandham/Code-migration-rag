"""Target workspace: the only code that writes to the target codebase.

Proposals are verified in a throwaway copy (`stage`) and reach the real target
only through `promote`, after review, tests and the approval gate.
"""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from ..contracts import Diff
from .runner import DEPENDENCY_DIRS

_PROTECTED = {".git", "node_modules", ".venv", "venv"}


class UnsafePathError(ValueError):
    """A proposal named a path outside the target, or inside a protected folder."""


def resolve_inside(root: Path, file_path: str) -> Path:
    """Resolve a proposed path, refusing anything that leaves `root`."""
    base = root.resolve()
    path = (base / file_path).resolve()
    if path == base or not path.is_relative_to(base):
        raise UnsafePathError(f"path is outside the target directory: {file_path!r}")
    if _PROTECTED & {part.lower() for part in path.relative_to(base).parts}:
        raise UnsafePathError(f"path is in a protected folder: {file_path!r}")
    return path


def apply_diffs(root: Path, diffs: list[Diff]) -> None:
    """Apply all diffs under `root`. Every path is checked before any write."""
    paths = [resolve_inside(root, d.file_path) for d in diffs]
    for path, diff in zip(paths, diffs):
        if diff.change_type == "delete":
            path.unlink(missing_ok=True)
        elif diff.change_type in ("create", "modify"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(diff.content)


class TargetWorkspace:
    """The real target directory."""

    def __init__(self, target_dir: str | Path) -> None:
        self.root = Path(target_dir).resolve()

    def read(self, file_path: str) -> str | None:
        """Current content of a target file, or None if there is none."""
        path = resolve_inside(self.root, file_path)
        return path.read_text() if path.is_file() else None

    def promote(self, diffs: list[Diff]) -> None:
        """Write an accepted proposal to the target."""
        apply_diffs(self.root, diffs)

    def stage(self, link_dependencies: bool = False) -> Path:
        """Copy the target to a temporary directory for verification."""
        staging = Path(tempfile.mkdtemp(prefix="mig_sandbox_")).resolve()
        if self.root.is_dir():
            shutil.copytree(
                self.root, staging, dirs_exist_ok=True, symlinks=True,
                ignore=shutil.ignore_patterns(".git", *DEPENDENCY_DIRS),
            )
            for name in DEPENDENCY_DIRS:
                if link_dependencies and (self.root / name).is_dir():
                    (staging / name).symlink_to(self.root / name, target_is_directory=True)
        return staging
