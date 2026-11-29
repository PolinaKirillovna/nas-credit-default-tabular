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
from typing import Any

import pandas as pd

from nas_credit.data.splitter import SplitIndices
from nas_credit.errors import ContainerRunError, SearchError
from nas_credit.models.spec import Activation, LayerSpec, MLPSpec, Normalization

logger = logging.getLogger(__name__)

CONTAINER_GRACE_SECONDS = 900
ARCHITECTURE_ACTIVATIONS: dict[str, Activation] = {
    "relu": Activation.RELU,
    "gelu": Activation.GELU,
    "silu": Activation.SILU,
    "tanh": Activation.TANH,
    "leakyrelu": Activation.LEAKY_RELU,
}


def best_member_spec(scratch_dir: Path, seed: int = 0) -> MLPSpec:
    """Translate the best Auto-PyTorch ensemble member into an :class:`MLPSpec`.

    Reads ``autopytorch_result_seed<seed>.json`` written by the container and
    converts the exported torch layer list into the project's spec format so
    the architecture can be retrained with the shared Trainer (the container
    does not expose per-epoch logs, and autoPyTorch 0.2.1 returns an empty
    incumbent dict, so the training recipe is the project default — see
    DECISIONS.md).

    Args:
        scratch_dir: the container bind-mount directory with per-seed results.
        seed: which seed's result file to read (the best member is identical
            across seeds in the committed runs).

    Returns:
        A spec named ``autopytorch_best`` reproducing the member's hidden
        layers; the output layer is dropped because the builder adds its own
        single-logit head.

    Raises:
        SearchError: when the result file or its architecture export is
            missing or contains no usable hidden layer.
    """
    result_path = scratch_dir / f"autopytorch_result_seed{seed}.json"
    if not result_path.exists():
        raise SearchError(f"No Auto-PyTorch result file at {result_path}")
    with result_path.open(encoding="utf-8") as handle:
        result = json.load(handle)
    architecture: list[dict[str, Any]] = result.get("best_member", {}).get("architecture", [])
    linear_entries = [entry for entry in architecture if entry.get("type") == "linear"]
    if not linear_entries:
        raise SearchError(f"No architecture export in {result_path}")

    layers: list[LayerSpec] = []
    current: dict[str, Any] | None = None
    for entry in architecture:
        if entry["type"] == "linear":
            if current is not None:
                layers.append(layer_from_group(current))
            current = {"width": int(entry["out"])}
        elif current is not None and entry["type"] == "activation":
            current["activation"] = entry.get("name", "relu")
        elif current is not None and entry["type"] == "batchnorm":
            current["normalization"] = Normalization.BATCH
        elif current is not None and entry["type"] == "layernorm":
            current["normalization"] = Normalization.LAYER
        elif current is not None and entry["type"] == "dropout":
            current["dropout"] = float(entry.get("p", 0.0))
    # ``current`` now holds the final linear layer — the 2-class output head.
    # It is dropped: the project builder appends its own Linear(width -> 1).
    if not layers:
        raise SearchError(f"Architecture in {result_path} has no hidden layers")
    return MLPSpec(name="autopytorch_best", layers=tuple(layers))


def layer_from_group(group: dict[str, Any]) -> LayerSpec:
    """Build one hidden :class:`LayerSpec` from a parsed linear-layer group.

    Auto-PyTorch's shaped backbone ends with a linear layer that has neither
    normalisation nor activation; :class:`LayerSpec` always applies an
    activation, so such layers are mapped to plain ReLU (the closest
    representable form — documented in DECISIONS.md).
    """
    activation = ARCHITECTURE_ACTIVATIONS.get(str(group.get("activation", "relu")), Activation.RELU)
    return LayerSpec(
        width=int(group["width"]),
        activation=activation,
        dropout=float(group.get("dropout", 0.0)),
        normalization=group.get("normalization", Normalization.NONE),
    )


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
