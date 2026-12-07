"""Pinned pure-Python wheels of the real-package test, for machines where nothing can be installed.

vendor/realtest2/ holds the wheels of realtest2_requirements.txt and their dependencies (all py3-none-any; jsonschema
is pinned to 4.17.3, the last release without a compiled dependency). A pure wheel is a zip of the installed files,
so unpacking it into one directory and putting that directory on PYTHONPATH is the same as installing it.

    python vendor.py realtest2      # unpack and print the directory (also done on demand by the local sandbox)
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGES = {"replscout-realtest2:1": "realtest2"}


def site_dir(name: str) -> Path:
    """Unpack vendor/<name>/*.whl once into a cache directory and return it."""
    wheels = sorted((HERE / "vendor" / name).glob("*.whl"))
    if not wheels:
        raise FileNotFoundError(f"no wheels in vendor/{name}")
    digest = hashlib.sha256("".join(f"{w.name}:{w.stat().st_size}" for w in wheels).encode()).hexdigest()[:12]
    target = Path.home() / ".cache" / "replscout" / f"{name}-{digest}"
    if not (target / ".complete").exists():
        target.mkdir(parents=True, exist_ok=True)
        for wheel in wheels:
            with zipfile.ZipFile(wheel) as archive:
                archive.extractall(target)
        (target / ".complete").write_text("\n".join(w.name for w in wheels))
    return target


if __name__ == "__main__":
    print(site_dir(sys.argv[1] if len(sys.argv) > 1 else "realtest2"))
