"""Preference pairs at the moment of a wrong submit: the student's (v20) submit against the teacher's next turn.

teacher.py continued every training task the student ended with a wrong `submit` from just before that submit, so
for each such task both models acted from the same state. Where the teacher went on to solve the task, its next turn
is the chosen action and the student's wrong submit the rejected one: a python call (look again, check the value)
or, when the right answer is already printed in the episode's tool output, a submit of that answer. One assistant
turn per side, so the tool outputs of a long continuation never enter the loss (Song et al. 2024, ETO, at step level).

    python build_dpo.py --student runs/v20-train runs/base-train --teachers runs/teacher1 runs/teacher7 ... --repo haalp/replscout-dpo
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from agent import BASE_PROMPT, TOOLS
from dagger import clean


def wire(message: dict) -> dict:
    """One schema for every message (the Arrow column is one struct): arguments as JSON text, absent keys as None."""
    message = clean(message)
    calls = message.get("tool_calls") or None
    if calls:
        calls = [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"],
                  "arguments": json.dumps(c["function"]["arguments"])}} for c in calls]
    return {"role": message["role"], "content": message.get("content") or "", "tool_calls": calls,
            "tool_call_id": message.get("tool_call_id"), "name": message.get("name")}


def call_name(message: dict) -> str | None:
    calls = message.get("tool_calls") or []
    return calls[0]["function"]["name"] if message.get("role") == "assistant" and len(calls) == 1 else None


def records(directory: str):
    for path in sorted(Path(directory).rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--student", nargs="+", required=True, help="student records (v20 and base on the training tasks)")
    parser.add_argument("--teachers", nargs="+", required=True)
    parser.add_argument("--repo")
    parser.add_argument("--out", default="dpo.jsonl")
    args = parser.parse_args()

    student = {}
    for directory in args.student:
        for r in records(directory):
            if not r["success"] and r["end"] == "submitted":
                student.setdefault(r["id"], []).append(r)
    rows, why, seen = [], {}, set()
    for directory in args.teachers:
        for t in records(directory):
            p = t.get("prefix_messages", 0)
            prefix = [clean(m) for m in t["messages"][:p]]
            s = next((r for r in student.get(t["id"], []) if [clean(m) for m in r["messages"][:p]] == prefix), None)
            reason = None
            if not (t["success"] and t["end"] == "submitted"):
                reason = "teacher failed"
            elif not p:
                reason = "not continued"
            elif s is None:
                reason = "no student episode with this prefix"
            elif call_name(s["messages"][p]) != "submit":
                reason = "student turn is not a submit"
            else:
                chosen = t["messages"][p]
                name = call_name(chosen)
                outputs = " ".join(m["content"] for m in t["messages"][:p] if m["role"] == "tool")
                if name == "python":
                    kind = "look"
                elif name == "submit" and str(t["expected"]) in outputs:
                    kind = "read"
                else:
                    reason = f"teacher turn {name}"
            if reason:
                why[reason] = why.get(reason, 0) + 1
                continue
            prompt = [wire(m) for m in t["messages"][:p]]
            prompt[0] = {**prompt[0], "content": BASE_PROMPT}
            key = (t["id"], json.dumps(wire(chosen)))
            if key in seen:
                why["duplicate"] = why.get("duplicate", 0) + 1
                continue
            seen.add(key)
            rows.append({"id": t["id"], "teacher": t["model"], "student": s["model"], "kind": kind, "package": t["kinds"][0], "prompt": prompt,
                         "chosen": [wire(chosen)], "rejected": [wire(s["messages"][p])], "tools": json.dumps(TOOLS)})
    random.Random(0).shuffle(rows)
    counts = {k: sum(r["kind"] == k for r in rows) for k in ("look", "read")}
    print(f"{sum(map(len, student.values()))} student wrong submits -> {len(rows)} pairs {counts} ({len({r['id'] for r in rows})} tasks); "
          f"skipped {why}", file=sys.stderr)
    with open(args.out, "w") as sink:
        for row in rows:
            sink.write(json.dumps(row) + "\n")
    if args.repo:
        from datasets import Dataset  # noqa: PLC0415  (only for the upload)

        Dataset.from_list(rows).push_to_hub(args.repo, private=True)
        print(args.repo, file=sys.stderr)


if __name__ == "__main__":
    main()
