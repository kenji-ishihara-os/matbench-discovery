"""Shareable bundle manifest tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

from scripts.local_mace_benchmark.bundle_manifest import build_bundle_manifest

if TYPE_CHECKING:
    from pathlib import Path


def test_bundle_manifest_excludes_its_own_recursive_hash(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "bundle-manifest.json").write_text("old\n", encoding="utf-8")
    report = build_bundle_manifest(tmp_path)
    assert report["file_count"] == 1
    assert report["files"][0]["path"] == "a.txt"
    assert "recursive self-hash" in report["self_hash_policy"]
