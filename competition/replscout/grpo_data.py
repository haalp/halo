"""Build the prompt set for online RL (replscout_env.py): real-package training tasks the policy does not always
solve, real-package tasks the base model solved directly (--familiar: where a known API should be used without
looking around), plus made-up-library training tasks so that skill is kept. Writes rows {prompt, answer, task}.

    python grpo_data.py --records runs/*.jsonl --out grpo.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import suites

REAL = {"q": "real-train", "u": "real-train2", "w": "real-train3", "x": "real-train4", "m": "real-train5"}


def row(suite: str, seed: int) -> dict:
    instance = suites.make_instance(suite, seed)
    user = f"A Python library named `{instance['library']}` is installed (import {instance['library']}).\n\n{instance['task']}"
    return {"prompt": user, "answer": str(int(instance["answer"])), "task": f"{suite}:{seed}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--records", nargs="+", required=True, help="greedy records of the starting policy and the base model on the training sets, and teacher records")
    parser.add_argument("--policy", default="v20-train", help="substring of the record paths that hold the starting policy's own episodes")
    parser.add_argument("--out", required=True)
    parser.add_argument("--solved-share", type=float, default=0.25, help="share of real tasks the policy already solves")
    parser.add_argument("--made-up", type=int, default=400)
    parser.add_argument("--base", default="base-train", help="substring of the record paths that hold the base model's episodes")
    parser.add_argument("--familiar", type=int, default=0, help="real tasks the base model solved with at most --direct-calls python calls")
    parser.add_argument("--direct-calls", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    policy, anyone, direct = {}, set(), set()
    for path in args.records:
        for line in Path(path).read_text().splitlines():
            record = json.loads(line)
            if record["id"][0] not in REAL or record["end"].startswith("model_error"):
                continue
            if record["success"]:
                anyone.add(record["id"])
            if args.policy in path:
                policy[record["id"]] = record["success"]
            if args.base in path and record["success"] and record["python_calls"] <= args.direct_calls:
                direct.add(record["id"])
    rng = random.Random(args.seed)
    failed = sorted(t for t, ok in policy.items() if not ok and t in anyone)  # solvable: some model solved it
    solved = sorted(t for t, ok in policy.items() if ok)
    keep = failed + rng.sample(solved, min(len(solved), int(len(failed) * args.solved_share / (1 - args.solved_share))))
    familiar = rng.sample(sorted(direct - set(keep)), min(args.familiar, len(direct - set(keep))))
    keep += familiar
    rows = [row(REAL[t[0]], int(t[1:])) for t in keep]
    rows += [row("broad", 500000 + i) for i in range(args.made_up * 2 // 3)]
    rows += [row("renamed-train", 310000 + i) for i in range(args.made_up // 3)]
    rng.shuffle(rows)
    with open(args.out, "w") as sink:
        for r in rows:
            sink.write(json.dumps(r) + "\n")
    print(f"policy records {len(policy)}, failed and solvable {len(failed)}, solved {len(solved)}, "
          f"base direct {len(direct)} ({len(familiar)} taken) -> {len(rows)} rows "
          f"({len(keep)} real, {len(rows) - len(keep)} made-up) -> {args.out}")


if __name__ == "__main__":
    main()
