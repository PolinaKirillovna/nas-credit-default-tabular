"""The repository obeys its own no-leading-underscore naming rule."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_leading_underscore_checker_passes() -> None:
    completed = subprocess.run(  # noqa: S603 - running our own checker script
        [sys.executable, str(REPO_ROOT / "scripts" / "check_no_leading_underscore.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout
