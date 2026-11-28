"""Drive the Auto-PyTorch search running inside a Docker container.

Auto-PyTorch officially supports Linux/Python 3.8 only, so the host exports
the data and split indices to a scratch directory, launches the container
(image ``autopytorch-nas``) and parses the JSON it writes back.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from pathlib import Path

import pandas as pd

from nas_credit.data.splitter import SplitIndices
from nas_credit.errors import ContainerRunError

logger = logging.getLogger(__name__)

CONTAINER_GRACE_SECONDS = 900


class AutoPyTorchRunner:
    """Export data, run the container per seed, collect test metrics."""

    def __init__(
        self,
        scratch_dir: Path,
        image: str = "autopytorch-nas",
        budget_s: int = 1500,
        per_run_s: int = 120,
    ) -> None:
        """Remember the scratch dir (bind mount) and the search budget."""
        self.scratch_dir = scratch_dir
        self.image = image
        self.budget_s = budget_s
        self.per_run_s = per_run_s

    def export_data(self, X: pd.DataFrame, y: pd.Series, indices: SplitIndices) -> None:
        """Write features, target and split indices into the bind-mount dir."""
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        # Categorical dtypes survive the parquet round-trip into the container.
        X.to_parquet(self.scratch_dir / "X.parquet")
        pd.DataFrame({"target": y}).to_parquet(self.scratch_dir / "y.parquet")
        indices.save(self.scratch_dir / "split.json")

    def run_seed(self, seed: int) -> dict[str, float | str]:
        """Run one container search; returns the parsed result JSON."""
        command = [
            "docker",
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "-v",
            f"{self.scratch_dir.resolve()}:/data",
            self.image,
            "--budget-s",
            str(self.budget_s),
            "--per-run-s",
            str(self.per_run_s),
            "--seed",
            str(seed),
        ]
        logger.info("Launching Auto-PyTorch container (seed=%d): %s", seed, " ".join(command))
        start = time.perf_counter()
        completed = subprocess.run(  # noqa: S603 - fixed argv, no shell, trusted image name
            command,
            capture_output=True,
            text=True,
            timeout=self.budget_s + CONTAINER_GRACE_SECONDS,
            check=False,
        )
        if completed.returncode != 0:
            raise ContainerRunError(
                f"Auto-PyTorch container failed (seed={seed}):\n{completed.stderr[-2000:]}"
            )
        result_path = self.scratch_dir / f"autopytorch_result_seed{seed}.json"
        with result_path.open(encoding="utf-8") as handle:
            result: dict[str, float | str] = json.load(handle)
        result["wall_seconds"] = time.perf_counter() - start
        return result
