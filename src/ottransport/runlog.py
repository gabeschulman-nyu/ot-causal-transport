"""Run metadata: every results folder records the git commit it was produced from."""
from __future__ import annotations

import subprocess


def git_commit() -> str:
    """HEAD of the working tree, with "-dirty" if tracked files differ from it."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"
