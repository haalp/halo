"""Paired comparison of two models on the same tasks: rates, the difference with a 95% bootstrap interval, and the
exact McNemar test on the tasks where only one of them succeeded.

    python stats.py A.jsonl B.jsonl [--metric success|strict_success|upass] [--cluster kind] [--valid ids.txt]

Records are agent.py records; the latest record of a task id counts, and a task missing or ended by a model error
on either side is left out. With --cluster kind, the bootstrap resamples whole clusters (the first kind of a task: for real
packages one package's tasks behave alike, so tasks are not independent).
"""

from __future__ import annotations

import argparse
import json
import random
from math import comb
from pathlib import Path


def load(path: str) -> dict[str, dict]:
    records = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            records[record["id"]] = record
    return {k: r for k, r in records.items() if not r["end"].startswith("model_error")}


def mcnemar(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value of the sign test on the discordant tasks."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(a: dict, b: dict, metric: str, cluster: str | None, valid: set[str] | None, rounds: int = 10000, seed: int = 0) -> dict:
    ids = sorted(k for k in a if k in b and (valid is None or k in valid))
    x = {k: bool(a[k].get(metric)) for k in ids}
    y = {k: bool(b[k].get(metric)) for k in ids}
    groups: dict[str, list[str]] = {}
    for k in ids:
        key = a[k].get("kinds", ["?"])[0] if cluster else k
        groups.setdefault(str(key), []).append(k)
    names = sorted(groups)
    rng = random.Random(seed)
    diffs = []
    for _ in range(rounds):
        sample = [k for g in (rng.choice(names) for _ in names) for k in groups[g]]
        diffs.append(100 * (sum(y[k] for k in sample) - sum(x[k] for k in sample)) / len(sample))
    diffs.sort()
    only_a = sum(x[k] and not y[k] for k in ids)
    only_b = sum(y[k] and not x[k] for k in ids)
    return {"tasks": len(ids), "clusters": len(names), "a": round(100 * sum(x.values()) / len(ids), 1),
            "b": round(100 * sum(y.values()) / len(ids), 1), "diff": round(100 * (sum(y.values()) - sum(x.values())) / len(ids), 1),
            "ci95": [round(diffs[int(0.025 * rounds)], 1), round(diffs[int(0.975 * rounds)], 1)],
            "only_a": only_a, "only_b": only_b, "mcnemar_p": float(f"{mcnemar(only_a, only_b):.2g}")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--metric", default="success")
    parser.add_argument("--cluster", choices=["kind"], help="resample whole clusters of tasks: the first of a record's kinds (a real task's package)")
    parser.add_argument("--valid", help="file of task ids to keep")
    args = parser.parse_args()
    valid = set(Path(args.valid).read_text().split()) if args.valid else None
    print(json.dumps(compare(load(args.a), load(args.b), args.metric, args.cluster, valid)))


if __name__ == "__main__":
    main()
