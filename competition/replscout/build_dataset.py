"""Build the SFT set: executed expert trajectories on generated libraries and on standard-library modules.

    python build_dataset.py --suite mix=100000:103500 --suite renamed-train=300000:300700 \\
        --suite known=200000:200600 --out data/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import suites
from expert import expert_trajectory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", action="append", required=True, metavar="NAME=START:END", help="a suite of suites.py and its seed range; repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=["local", "docker"], default="local")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mistakes", type=float, default=0.0, help="share of unfamiliar-library trajectories that show a slip and its recovery")
    parser.add_argument("--per-turn", action="store_true", help="one row per assistant turn (for train_on_last_assistant_only), never ending on a slip")
    args = parser.parse_args()

    jobs = []
    for spec in args.suite:
        name, seeds = spec.split("=")
        jobs += [(name, seed) for seed in range(*map(int, seeds.split(":")))]

    def work(job):
        suite, seed = job
        try:
            slip = suite != "known" and random.Random(seed * 31 + 7).random() < args.mistakes
            row = expert_trajectory(suites.make_instance(suite, seed), backend=args.backend, mistake=slip)
        except RuntimeError as error:
            print(str(error)[:300], file=sys.stderr)
            return None
        row["suite"] = suite
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(work, jobs))
    rows = [row for row in results if row is not None]
    slips = sum(bool(row["skip_turns"]) for row in rows)
    if args.per_turn:
        expanded = []
        for row in rows:
            turns = [i for i, message in enumerate(row["messages"]) if message["role"] == "assistant" and i not in row["skip_turns"]]
            for number, index in enumerate(turns):
                expanded.append({**row, "id": f"{row['id']}#{number}", "messages": row["messages"][: index + 1]})
        rows = expanded
    random.Random(0).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as sink:
        for row in rows:
            # Messages and tools go in as JSON text: rows differ in their keys, which a columnar file cannot hold.
            sink.write(json.dumps({"id": row["id"], "suite": row["suite"], "steps": row["steps"], "kinds": ",".join(row["kinds"]), "messages": json.dumps(row["messages"]), "tools": json.dumps(row["tools"])}) + "\n")
    chars = sorted(len(row["messages"]) if isinstance(row["messages"], str) else sum(len(json.dumps(m)) for m in row["messages"]) for row in rows)
    print(f"{slips} trajectories with a slip and its recovery", file=sys.stderr)
    print(f"{len(rows)} rows of {len(jobs)} jobs -> {out}; characters per row: median {chars[len(chars) // 2]}, max {chars[-1]}", file=sys.stderr)


if __name__ == "__main__":
    main()
