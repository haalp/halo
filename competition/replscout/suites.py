"""The task suites by name: which generator makes an instance of each."""

from __future__ import annotations

import json
from pathlib import Path

import known
import libgen
import libgen2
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


def _from_file(name: str):
    """Tasks on real third-party packages, from the file build_real.py wrote inside the sandbox image."""
    cache: dict[int, dict] = {}

    def make(seed: int) -> dict:
        if not cache:
            path = Path(__file__).with_name(name)
            cache.update({task["seed"]: task for task in map(json.loads, path.read_text().splitlines())})
        return dict(cache[seed])

    return make


SUITES["real"] = _from_file("realpkg_tasks.jsonl")  # real PyPI packages under their own names (Dockerfile.real)
SUITES["real-train"] = _from_file("realtrain_tasks.jsonl")  # other real packages; training rows only
SUITES["real-train2"] = _from_file("realtrain2_tasks.jsonl")  # a third set of packages, for the second correction round
SUITES["real-train3"] = _from_file("realtrain3_tasks.jsonl")  # a fourth set, for the third round
SUITES["real-test"] = _from_file("realtest_tasks.jsonl")  # first real test; used on 8 Dec to diagnose v14, so a dev set since
SUITES["real-train4"] = _from_file("realtrain4_tasks.jsonl")  # tasks written by an LLM on new packages, answers checked by execution (gen_tasks.py)
SUITES["real-dev2"] = _from_file("realdev2_tasks.jsonl")  # the same, on packages held out of real-train4: development only
SUITES["real-train5"] = _from_file("realtrain5_tasks.jsonl")  # harder LLM-written tasks (several chained steps), answers checked by execution
SUITES["real-dev3"] = _from_file("realdev3_tasks.jsonl")  # the same, on the packages held out of real-train4 and real-train5: development only
SUITES["real-test2"] = _from_file("realtest2_tasks.jsonl")  # the final test (8 Dec): packages in no other file; never trained or tuned on
EVAL_SUITES = ["lib", "mix", "heldout", "renamed", "known", "final", "real"]


def make_instance(suite: str, seed: int) -> dict:
    return SUITES[suite](seed)
