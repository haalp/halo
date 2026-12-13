"""Pinned pure-Python wheels of the real-package test, for machines where nothing can be installed.

vendor/realtest2/ holds the wheels of realtest2_requirements.txt and their dependencies (all py3-none-any; jsonschema
is pinned to 4.17.3, the last release without a compiled dependency). A pure wheel is a zip of the installed files,
so unpacking it into one directory and putting that directory on PYTHONPATH is the same as installing it.
A wheel over 10 MB (babel, which cron-descriptor needs) is kept in parts of under 10 MB, the repository's file
limit (<name>.whl.part1, .part2, ...), and joined again before unpacking.

    python vendor.py realtest2      # unpack and print the directory (also done on demand by the local sandbox)
"""

from __future__ import annotations

import hashlib
import io
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGES = {"replscout-realtest2:1": "realtest2"}


def _parts(wheel: Path) -> list[Path]:
    return sorted(wheel.parent.glob(wheel.name + ".part*"), key=lambda p: int(p.name.rsplit("part", 1)[1]))


def _read(wheel: Path) -> bytes:
    return wheel.read_bytes() if wheel.exists() else b"".join(p.read_bytes() for p in _parts(wheel))


def _size(wheel: Path) -> int:
    return wheel.stat().st_size if wheel.exists() else sum(p.stat().st_size for p in _parts(wheel))


def site_dir(name: str) -> Path:
    """Unpack vendor/<name>/*.whl once into a cache directory and return it."""
    folder = HERE / "vendor" / name
    wheels = sorted(folder.glob("*.whl")) + sorted({p.with_suffix("") for p in folder.glob("*.whl.part*")})
    if not wheels:
        raise FileNotFoundError(f"no wheels in vendor/{name}")
    digest = hashlib.sha256("".join(f"{w.name}:{_size(w)}" for w in wheels).encode()).hexdigest()[:12]
    target = Path.home() / ".cache" / "replscout" / f"{name}-{digest}"
    if not (target / ".complete").exists():
        # Unpack into a private directory and move it into place in one rename: tasks that start at the same time,
        # in threads or in other processes, never see or write a half-unpacked directory.
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=target.name + ".", dir=target.parent))
        for wheel in wheels:
            with zipfile.ZipFile(io.BytesIO(_read(wheel))) as archive:
                archive.extractall(staging)
        (staging / ".complete").write_text("\n".join(w.name for w in wheels))
        try:
            staging.rename(target)
        except OSError:  # another task finished first; its copy is the same
            shutil.rmtree(staging, ignore_errors=True)
            if not (target / ".complete").exists():
                raise
    return target


if __name__ == "__main__":
    print(site_dir(sys.argv[1] if len(sys.argv) > 1 else "realtest2"))
