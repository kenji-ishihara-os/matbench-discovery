"""Official-artifact comparison contract tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.compare_reference import _strict_result


def test_metric_parity_and_artifact_completeness_are_independent() -> None:
    result = _strict_result(
        {"status": "pass", "checked": 3, "mismatches": []},
        completeness_pass=False,
        completeness_details={"missing_count": 38},
    )
    assert result["metric_parity"] == "pass"
    assert result["artifact_completeness"] == "fail"
    assert result["strict_overall"] == "fail"

    mismatch = _strict_result(
        {
            "status": "fail",
            "checked": 3,
            "mismatches": [{"reason": "value_mismatch"}],
        },
        completeness_pass=True,
        completeness_details={},
    )
    assert mismatch["metric_parity"] == "fail"
    assert mismatch["artifact_completeness"] == "pass"
    assert mismatch["strict_overall"] == "fail"
