"""Teacher episodes: a stronger model solves the training tasks the student could not, in the same REPL harness.

Self-distillation only repeats what the student already does right sometimes. Here a stronger model (Mistral API)
plays the tasks listed in --ids (training tasks the base model failed) with the same tools and step limit; its
successful episodes become training rows through selfdistill.py, like any other record. With --records, a task whose
student episode ended in a wrong `submit` is continued from just before that submit instead of from the start, so the
teacher shows what to do from the state the student actually reached.

    python teacher.py --ids teacher_ids.txt --out teacher.jsonl      # from the start
    python teacher.py --records student/*.jsonl --out teacher2.jsonl  # the student's failed tasks, wrong submits continued
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import suites
from agent import run_episode

SUITE_OF = {"q": "real-train", "u": "real-train2", "w": "real-train3", "x": "real-train4", "m": "real-train5"}


def before_submit(messages: list[dict]) -> list[dict] | None:
    """The episode up to (not including) the assistant turn that called submit; None if there is nothing to continue."""
    for i, message in enumerate(messages):
        if message["role"] == "assistant" and any((c.get("function") or {}).get("name") == "submit" for c in message.get("tool_calls") or []):
            return messages[:i] if i > 2 else None
    return None


def after_turns(messages: list[dict], turns: int) -> list[dict] | None:
    """The episode up to the end of its `turns`-th assistant turn (with that turn's tool results)."""
    seen = 0
    for i, message in enumerate(messages):
        if message["role"] == "assistant":
            seen += 1
            if seen > turns:
                return messages[:i]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ids", help="file with one task id per line (q12, m3, ...); default: every failed task in --records")
    parser.add_argument("--records", nargs="*", default=[], help="student records: wrong submits are continued, not restarted")
    parser.add_argument("--cut-step-limit", type=int, default=0,
                        help="continue episodes that ran out of steps from the end of this turn (0: start them over)")
    parser.add_argument("--only", choices=["submitted", "step_limit"], help="take only student failures that ended this way")
    parser.add_argument("--model", default="mistral-medium-latest")
    parser.add_argument("--base-url", default="https://api.mistral.ai/v1")
    parser.add_argument("--api-key-env", default="MISTRAL_API_KEY")
    parser.add_argument("--condition", default="careful")
    parser.add_argument("--backend", default="local")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    api_key = os.environ.get(args.api_key_env, "")
    if not api_key:
        sys.exit(f"{args.api_key_env} is not set")
    ids = [line.strip() for line in Path(args.ids).read_text().split() if line.strip()] if args.ids else []
    prefixes = {}
    for path in args.records:
        for line in Path(path).read_text().splitlines():
            record = json.loads(line)
            if args.only and record["end"] != args.only:
                continue
            if not args.ids and not record["success"] and not record["end"].startswith("model_error"):
                ids.append(record["id"])
            if not record["success"] and record["end"] == "step_limit" and args.cut_step_limit:
                cut = after_turns(record["messages"], args.cut_step_limit)
                if cut:
                    prefixes[record["id"]] = cut
            if not record["success"] and record["end"] == "submitted":
                cut = before_submit(record["messages"])
                if cut:
                    prefixes[record["id"]] = cut
    out = Path(args.out)
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [i for i in ids if i not in done and i[0] in SUITE_OF]
    lock = threading.Lock()

    def work(task_id: str) -> dict:
        instance = suites.make_instance(SUITE_OF[task_id[0]], int(task_id[1:]))
        record = run_episode(instance, model=args.model, base_url=args.base_url, api_key=api_key, condition=args.condition,
                             backend=args.backend, prefix=prefixes.get(task_id))
        if record["end"].startswith("model_error") and task_id in prefixes:  # the API refused the student's turns: start over
            record = run_episode(instance, model=args.model, base_url=args.base_url, api_key=api_key,
                                 condition=args.condition, backend=args.backend)
        return record

    wins = 0
    with ThreadPoolExecutor(args.concurrency) as pool, out.open("a") as sink:
        futures = {pool.submit(work, i): i for i in todo}
        for count, future in enumerate(as_completed(futures), start=1):
            try:
                record = future.result()
            except Exception as error:
                print(f"{futures[future]}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                continue
            if record["end"].startswith("model_error"):
                print(f"[{count}/{len(todo)}] {record['id']} {record['end'][:120]}", flush=True)
                continue
            wins += record["success"]
            with lock:
                sink.write(json.dumps(record) + "\n")
                sink.flush()
            print(f"[{count}/{len(todo)}] {record['id']} success={record['success']} calls={record['python_calls']} prefix={record.get('prefix_messages', 0)} end={record['end']} wins={wins}", flush=True)


if __name__ == "__main__":
    main()
