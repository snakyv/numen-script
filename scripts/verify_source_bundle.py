"""Verify the release source manifest using only Python's standard library."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

MANIFEST_NAME = "RELEASE_MANIFEST.json"


def verify_bundle(root: Path) -> dict:
    root = Path(root).resolve()
    errors: list[str] = []
    verified = 0
    manifest = root / MANIFEST_NAME
    try:
        if manifest.is_symlink():
            raise ValueError("Manifest must not be a symlink")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != 1:
            raise ValueError("Unsupported source manifest")
        entries = payload.get("files")
        if not isinstance(entries, list) or not entries:
            raise ValueError("Manifest has no file entries")
    except (OSError, ValueError) as exc:
        return {"valid": False, "verified_files": 0, "errors": [str(exc)]}
    seen: set[str] = set()
    for entry in entries:
        name = entry.get("path") if isinstance(entry, dict) else None
        try:
            if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\x00" in name:
                raise ValueError("Invalid manifest path")
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != name:
                raise ValueError("Non-canonical manifest path")
            if name in seen or name == MANIFEST_NAME:
                raise ValueError("Duplicate or self-referencing manifest entry")
            seen.add(name)
            digest = entry.get("sha256")
            size = entry.get("bytes")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid SHA-256")
            if type(size) is not int or size < 0:
                raise ValueError("Invalid byte count")
            path = root
            for component in relative.parts:
                path = path / component
                if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                    raise ValueError("Source links are not permitted")
            if not path.is_file():
                raise ValueError("Source file is missing")
            actual = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    actual.update(block)
            if path.stat().st_size != size or actual.hexdigest() != digest:
                raise ValueError("Source file changed")
            verified += 1
        except (OSError, ValueError) as exc:
            errors.append(f"{name!r}: {exc}")
    return {"valid": not errors, "verified_files": verified, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = verify_bundle(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
