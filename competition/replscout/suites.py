"""The task suites by name: which generator makes an instance of each."""

from __future__ import annotations

import json
from pathlib import Path

import known
import libgen
import libgen2
import realtrain
import renamed

SUITES = {
    "lib": libgen.make_instance,  # first profile: six API kinds, one flat module
    "mix": lambda seed: libgen2.make_instance(seed, "train"),  # second profile, the nine training kinds
    "wide": lambda seed: libgen2.make_instance(seed, "wide"),  # the nine kinds and four more; training rows only
    "broad": lambda seed: libgen2.make_instance(seed, "broad"),  # nineteen kinds; training rows only
    "heldout": lambda seed: libgen2.make_instance(seed, "heldout"),
    "final": lambda seed: libgen2.make_instance(seed, "final"),  # four kinds written after training was fixed  # kinds no training row holds
    "renamed": lambda seed: renamed.make_instance(seed, "eval"),  # real stdlib APIs renamed, modules no training row holds
    "renamed-train": lambda seed: renamed.make_instance(seed, "train"),
    "known": known.make_instance,  # standard-library modules under their own names
}


def _real(seed: int) -> dict:
    """A task on a real third-party package, from the file build_real.py wrote inside the sandbox image."""
    if not _REAL:
        path = Path(__file__).with_name("realpkg_tasks.jsonl")
        _REAL.update({task["seed"]: task for task in map(json.loads, path.read_text().splitlines())})
    return dict(_REAL[seed])


_REAL: dict[int, dict] = {}
SUITES["real-train"] = realtrain.make_task  # other real packages; training rows only
SUITES["real"] = _real  # real PyPI packages under their own names, in the image of Dockerfile.real
EVAL_SUITES = ["lib", "mix", "heldout", "renamed", "known", "final", "real"]


def make_instance(suite: str, seed: int) -> dict:
    return SUITES[suite](seed)
