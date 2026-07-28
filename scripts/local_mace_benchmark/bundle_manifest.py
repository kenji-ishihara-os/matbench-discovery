"""Write a SHA-256 manifest for a shareable review bundle."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from matbench_discovery.phonons.pipeline import atomic_write_json
from scripts.local_mace_benchmark.provenance import utc_now
from scripts.local_mace_benchmark.runtime import canonical_hash


def _sha256_regular(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_bundle_manifest(
    bundle_dir: str | Path,
    *,
    output_name: str = "bundle-manifest.json",
) -> dict[str, object]:
    """Hash every regular bundle file except the manifest being generated."""
    root = Path(bundle_dir).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    output = root / output_name
    files = [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_regular(path),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path != output
    ]
    return {
        "schema_version": 1,
        "generated_at": utc_now(),
        "bundle_root": str(root),
        "files": files,
        "file_count": len(files),
        "files_manifest_hash": canonical_hash(files),
        "self_hash_policy": (
            f"{output_name} is excluded to avoid a recursive self-hash. Verify its "
            "contents through the listed per-file hashes and files_manifest_hash."
        ),
    }


def main(raw_args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_dir")
    parser.add_argument("--output-name", default="bundle-manifest.json")
    args = parser.parse_args(raw_args)
    root = Path(args.bundle_dir).resolve()
    report = build_bundle_manifest(root, output_name=args.output_name)
    atomic_write_json(str(root / args.output_name), report)
    print(root / args.output_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
