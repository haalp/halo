"""The task suites by name: which generator makes an instance of each."""

from __future__ import annotations

import known
import libgen
import libgen2
import renamed

SUITES = {
    "lib": libgen.make_instance,  # first profile: six API kinds, one flat module
    "mix": lambda seed: libgen2.make_instance(seed, "train"),  # second profile, the nine training kinds
    "wide": lambda seed: libgen2.make_instance(seed, "wide"),  # the nine kinds and four more; training rows only
    "heldout": lambda seed: libgen2.make_instance(seed, "heldout"),  # kinds no training row holds
    "renamed": lambda seed: renamed.make_instance(seed, "eval"),  # real stdlib APIs renamed, modules no training row holds
    "renamed-train": lambda seed: renamed.make_instance(seed, "train"),
    "known": known.make_instance,  # standard-library modules under their own names
}
EVAL_SUITES = ["lib", "mix", "heldout", "renamed", "known"]


def make_instance(suite: str, seed: int) -> dict:
    return SUITES[suite](seed)
