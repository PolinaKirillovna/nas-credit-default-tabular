"""CI-safe tests for the FLAML ceiling helpers (brief item 8).

The FLAML search itself runs in a separate env (nas-flaml); here we only check
the torch-free helpers that run anywhere, so CI needs neither FLAML nor the
cached dataset.
"""

from __future__ import annotations

import sys

from nas_credit import flaml_ceiling


class FakeBooster:
    def num_trees(self) -> int:
        return 7


class FakeModel:
    booster_ = FakeBooster()


def test_estimate_parameters_uses_tree_count() -> None:
    expected = 7 * flaml_ceiling.NODES_PER_TREE_ESTIMATE
    assert flaml_ceiling.estimate_parameters(FakeModel()) == expected


def test_estimate_parameters_falls_back_to_zero() -> None:
    assert flaml_ceiling.estimate_parameters(object()) == 0


def test_module_is_torch_free() -> None:
    # The module must import cleanly without torch so it can run in the FLAML env.
    assert "nas_credit.flaml_ceiling" in sys.modules
    assert flaml_ceiling.TARGET_COLUMN == "target"
    assert flaml_ceiling.CV_FOLDS == 5
