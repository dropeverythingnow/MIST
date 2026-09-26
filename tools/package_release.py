#!/usr/bin/env python3
"""Create a clean submission archive and a checksum manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT.parent / "MIST_submission.zip"


def excluded(path: Path) -> bool:
    relative = path.relative_to(ROOT)
    return (
        ".git" in relative.parts
        or "__pycache__" in relative.parts
        or path.suffix in {".pyc", ".pyo"}
        or (relative.parts and relative.parts[0] == "outputs" and path.name != ".gitkeep")
        or path.name == "release_manifest.json"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    archive = args.output.resolve()
    files = sorted(
        path for path in ROOT.rglob("*") if path.is_file() and not excluded(path)
    )
    manifest = {
        "package": "MIST minimal submission",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "files": {
            path.relative_to(ROOT).as_posix(): {
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        },
    }
    manifest_path = ROOT / "release_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    files.append(manifest_path)

    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as handle:
        for path in sorted(files):
            handle.write(path, arcname=path.relative_to(ROOT).as_posix())
    print(
        json.dumps(
            {
                "archive": str(archive),
                "files": len(files),
                "bytes": archive.stat().st_size,
                "sha256": sha256(archive),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
