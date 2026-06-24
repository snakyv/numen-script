from __future__ import annotations

import argparse
import fnmatch
import zipfile
from pathlib import Path

DEFAULT_EXCLUDES = (
    ".git/*",
    ".venv/*",
    "venv/*",
    "env/*",
    ".env",
    ".env.*",
    "logs/*",
    ".temp/*",
    "output/*",
    "__pycache__/*",
    "*.pyc",
    "*.pyo",
    ".pytest_cache/*",
    ".mypy_cache/*",
    ".ruff_cache/*",
    "*.sqlite",
    "*.sqlite3",
    "*.db",
)

INCLUDE_ENV_EXAMPLE = ".env.example"


def should_exclude(relative_path: str, excludes: tuple[str, ...] = DEFAULT_EXCLUDES) -> bool:
    normalized = relative_path.replace("\\", "/")

    if normalized == INCLUDE_ENV_EXAMPLE:
        return False

    parts = normalized.split("/")
    if "__pycache__" in parts:
        return True

    return any(fnmatch.fnmatch(normalized, pattern) for pattern in excludes)


def create_debug_package(project_root: Path, output_path: Path) -> Path:
    project_root = project_root.resolve()
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(project_root.rglob("*")):
            if not path.is_file():
                continue

            if path.resolve() == output_path:
                continue

            relative = path.relative_to(project_root).as_posix()

            if should_exclude(relative):
                continue

            archive.write(path, relative)

    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a safe redacted debug ZIP package.")
    parser.add_argument("--root", default=".", help="Project root. Default: current directory.")
    parser.add_argument(
        "--output",
        default="numen_debug_package.zip",
        help="Output ZIP path. Default: numen_debug_package.zip",
    )
    args = parser.parse_args()

    created = create_debug_package(Path(args.root), Path(args.output))
    print(f"Created safe debug package: {created}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
