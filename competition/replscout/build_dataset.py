"""Build the SFT set: executed expert trajectories on generated libraries and on standard-library modules.

    python build_dataset.py --seeds 100000:104000 --known-seeds 200000:200600 --out data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import known
import libgen
from expert import expert_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", required=True, help="start:end of the generated-library seeds")
    parser.add_argument("--known-seeds", default="", help="start:end of the standard-library seeds")
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=["local", "docker"], default="local")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    jobs = [("lib", s) for s in range(*map(int, args.seeds.split(":")))]
    if args.known_seeds:
        jobs += [("known", s) for s in range(*map(int, args.known_seeds.split(":")))]

    def work(job):
        kind, seed = job
        instance = libgen.make_instance(seed) if kind == "lib" else known.make_instance(seed)
        return expert_trajectory(instance, backend=args.backend)

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(work, jobs))
    random.Random(0).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as sink:
        for row in rows:
            sink.write(json.dumps(row) + "\n")
    chars = sorted(sum(len(json.dumps(m)) for m in row["messages"]) for row in rows)
    print(f"{len(rows)} rows -> {out}; characters per row: median {chars[len(chars) // 2]}, max {chars[-1]}", file=sys.stderr)


if __name__ == "__main__":
    main()
