"""Dynamic model inventory tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.inventory import is_oam_candidate, load_inventory


def test_oam_filter_requires_active_and_omat24_or_oam_marker() -> None:
    assert is_oam_candidate(
        {
            "lifecycle": "active",
            "model_key": "example",
            "training_sets": ["MPtrj", "OMat24"],
        }
    )
    assert is_oam_candidate(
        {
            "lifecycle": "active",
            "model_name": "Example OAM",
            "training_sets": ["MPtrj"],
        }
    )
    assert not is_oam_candidate(
        {
            "lifecycle": "superseded",
            "model_key": "old-oam",
            "training_sets": ["OMat24"],
        }
    )
    assert not is_oam_candidate(
        {
            "lifecycle": "active",
            "model_key": "plain-model",
            "training_sets": ["MPtrj"],
        }
    )


def test_current_inventory_contains_required_oam_models() -> None:
    rows = load_inventory(__file__.rsplit("/tests/", maxsplit=1)[0])
    by_key = {row["model_key"]: row for row in rows}
    for key in (
        "esen-30m-oam",
        "eqv2-m-omat-salex-mp",
        "equiformer-v3-oam",
    ):
        assert by_key[key]["oam_candidate"] is True
    assert by_key["mace-mp-0"]["historical_environment"]
