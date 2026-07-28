"""Calculator-contract helper tests."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.local_mace_benchmark.calculator_contract import (
    _finite_array,
    _model_metadata,
)


def test_finite_array_enforces_shape_and_values() -> None:
    array = _finite_array([[1, 2, 3]], (1, 3), "forces")
    assert array.shape == (1, 3)
    with pytest.raises(ValueError, match="shape"):
        _finite_array([[1, 2, 3]], (3,), "forces")
    with pytest.raises(ValueError, match="NaN"):
        _finite_array([np.nan], (1,), "energy")


def test_model_metadata_records_architecture_and_energy_transform() -> None:
    contraction = SimpleNamespace(correlation=3)
    model = SimpleNamespace(
        atomic_numbers=np.array([1, 14]),
        node_embedding=SimpleNamespace(
            linear=SimpleNamespace(irreps_in="2x0e", irreps_out="128x0e")
        ),
        interactions=[
            SimpleNamespace(
                linear=SimpleNamespace(irreps_in="128x0e", irreps_out="128x0e")
            )
        ],
        products=[
            SimpleNamespace(
                symmetric_contractions=SimpleNamespace(contractions=[contraction])
            )
        ],
        pair_repulsion=True,
        pair_repulsion_fn=SimpleNamespace(),
        apply_cutoff=True,
        scale_shift=SimpleNamespace(
            scale=np.array([2.5]), shift=np.array([0.1])
        ),
    )

    metadata = _model_metadata(SimpleNamespace(models=[model]))

    assert metadata["node_embedding.irreps_out"] == "128x0e"
    assert metadata["interaction_irreps"] == [
        {"irreps_in": "128x0e", "irreps_out": "128x0e"}
    ]
    assert metadata["product_correlations"] == [[3]]
    assert metadata["pair_repulsion"] is True
    assert metadata["scale_shift.scale"] == [2.5]
