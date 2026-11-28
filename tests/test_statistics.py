"""Unit tests for the confidence-interval helper."""

from __future__ import annotations

import numpy as np
import pytest

from nas_credit.evaluation.statistics import confidence_interval


def test_single_value_has_zero_half_width() -> None:
    mean, half_width = confidence_interval([0.75])
    assert mean == pytest.approx(0.75)
    assert half_width == 0.0


def test_matches_known_t_interval() -> None:
    # For [1, 2, 3, 4, 5]: mean 3, s = sqrt(2.5), t_{0.975,4} = 2.7764.
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, half_width = confidence_interval(values, confidence=0.95)
    expected_half = 2.7764 * np.sqrt(2.5) / np.sqrt(5)
    assert mean == pytest.approx(3.0)
    assert half_width == pytest.approx(expected_half, rel=1e-3)


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="at least one value"):
        confidence_interval([])


def test_wider_confidence_gives_wider_interval() -> None:
    values = [0.1, 0.2, 0.3, 0.4]
    unused_mean, half_90 = confidence_interval(values, confidence=0.90)
    unused_mean2, half_99 = confidence_interval(values, confidence=0.99)
    assert half_99 > half_90
