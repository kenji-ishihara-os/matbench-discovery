"""Calculator-contract helper tests."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.local_mace_benchmark.calculator_contract import _finite_array


def test_finite_array_enforces_shape_and_values() -> None:
    array = _finite_array([[1, 2, 3]], (1, 3), "forces")
    assert array.shape == (1, 3)
    with pytest.raises(ValueError, match="shape"):
        _finite_array([[1, 2, 3]], (3,), "forces")
    with pytest.raises(ValueError, match="NaN"):
        _finite_array([np.nan], (1,), "energy")
