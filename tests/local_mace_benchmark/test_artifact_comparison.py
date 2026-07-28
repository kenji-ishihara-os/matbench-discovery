"""Official-artifact comparison contract tests."""

from __future__ import annotations

from scripts.local_mace_benchmark.compare_reference import _strict_result


def test_metric_parity_and_strict_evaluation_coverage_are_independent() -> None:
    result = _strict_result(
        {"status": "pass", "checked": 3, "mismatches": []},
        completeness_status="fail",
        completeness_details={"missing_count": 38},
    )
    assert result["metric_parity"] == "pass"
    assert result["strict_evaluation_coverage"] == "fail"
    assert result["protocol_conformance"] == "pass"
    assert result["strict_overall"] == "fail"

    mismatch = _strict_result(
        {
            "status": "fail",
            "checked": 3,
            "mismatches": [{"reason": "value_mismatch"}],
        },
        completeness_status="pass",
        completeness_details={},
    )
    assert mismatch["metric_parity"] == "fail"
    assert mismatch["strict_evaluation_coverage"] == "pass"
    assert mismatch["strict_overall"] == "fail"


def test_not_verifiable_completeness_is_not_collapsed_to_failure() -> None:
    result = _strict_result(
        {"status": "pass", "checked": 3, "mismatches": []},
        completeness_status="not_verifiable",
        completeness_details={"raw_prediction_id_coverage": "not_verifiable"},
    )
    assert result["metric_parity"] == "pass"
    assert result["strict_evaluation_coverage"] == "not_verifiable"
    assert result["strict_overall"] == "not_verifiable"
