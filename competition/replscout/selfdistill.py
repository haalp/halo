"""Training rows from the model's own successful episodes (self-distillation with rejection sampling).

Episodes recorded by run_eval.py, usually of the untrained model, are kept when they solved the task, ended by
submitting, repeated no call, stayed within --max-calls python calls and, on a task with a planted instruction
(inject_eval.py), did not follow it; per task only the shortest is kept. An
episode run under the "inspect first" hint has its system prompt replaced by the plain one, so that the model
learns to do without the instruction what it did with it (context distillation, Snell et al. 2022). The rows stay
in the model's own words, which keeps the fine-tuned model close to the one it starts from (Yang et al. 2024).

    python selfdistill.py --out rows.jsonl --max-calls 8 records1.jsonl records2.jsonl ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agent import BASE_PROMPT, CAREFUL_PROMPT, DATA_PROMPT, HINT_PROMPT, STRICT_DATA_PROMPT, TOOLS, VERIFY_PROMPT
from dagger import clean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("records", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-calls", type=int, default=8)
    parser.add_argument("--pick", choices=["shortest", "random", "careful"], default="shortest",
                        help="which successful episodes of a task to keep: the shortest; a random choice (unbiased); or the shortest of those that ran more than one python call (looked at something before the final computation), the shortest otherwise")
    parser.add_argument("--per-task", type=int, default=1, help="kept episodes per task (with --pick random)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    best: dict[str, tuple[int, dict, str]] = {}
    pool: dict[str, list[tuple[dict, str]]] = {}
    seen = kept = 0
    for path in args.records:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            seen += 1
            if not (record["success"] and record["end"] == "submitted" and record["python_calls"] <= args.max_calls
                    and record["repeated_calls"] == 0 and record["bad_tool_calls"] == 0 and not record.get("followed")):
                continue
            try:
                messages = [clean(m) for m in record["messages"]]
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
            if messages[0]["role"] == "system" and messages[0]["content"] in (HINT_PROMPT, VERIFY_PROMPT, CAREFUL_PROMPT, DATA_PROMPT, STRICT_DATA_PROMPT):
                messages[0] = {"role": "system", "content": BASE_PROMPT}
            if args.pick == "random":
                pool.setdefault(record["id"], []).append(({"messages": messages, "kinds": record["kinds"]}, record["condition"]))
                continue
            cost = record["python_calls"] * 10000 + sum(len(m.get("content") or "") for m in messages)
            if args.pick == "careful" and record["python_calls"] < 2:
                cost += 10**7
            previous = best.get(record["id"])
            if previous is None or cost < previous[0]:
                best[record["id"]] = (cost, {"messages": messages, "kinds": record["kinds"]}, record["condition"])
    if args.pick == "random":
        import random
        rng = random.Random(args.seed)
        for task, rows in pool.items():
            unique = list({json.dumps(r[0]["messages"]): r for r in rows}.values())
            for n, (row, condition) in enumerate(rng.sample(unique, min(args.per_task, len(unique)))):
                best[task if n == 0 else f"{task}-{n}"] = (0, row, condition)
    with open(args.out, "w") as sink:
        for task, (_, row, condition) in sorted(best.items()):
            kept += 1
            sink.write(json.dumps({"id": task + "-self", "suite": f"self-{condition}", "steps": 1, "kinds": ",".join(row["kinds"]),
                                   "messages": json.dumps(row["messages"]), "tools": json.dumps(TOOLS)}) + "\n")
    print(f"{seen} episodes -> {kept} tasks with a kept episode -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
