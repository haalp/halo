"""Score a model on generated never-seen-library tasks.

    python run_eval.py --model ministral-8b-latest --condition bare --seeds 1000:1100 --out runs/base.jsonl

The endpoint is any OpenAI-compatible server: --base-url (default: the Mistral API) and the key in the
variable that --api-key-env names. For a vLLM server: --base-url $VLLM_SERVER_URL/v1 --api-key-env VLLM_API_KEY.
Finished episodes are appended to --out, and a rerun skips them.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import suites
from agent import CONDITIONS, run_episode


def summarize(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {"episodes": 0}
    mean = lambda key: round(sum(r[key] for r in records) / n, 2)
    calls = sum(r["python_calls"] for r in records) or 1
    errors = collections.Counter(e for r in records for e in r["errors"])
    return {
        "episodes": n,
        "success": round(sum(r["success"] for r in records) / n, 3),
        "strict_success": round(sum(r.get("strict_success", r["success"]) for r in records) / n, 3),
        "success_1step": rate([r for r in records if r["steps"] == 1]),
        "success_2step": rate([r for r in records if r["steps"] == 2]),
        "submitted": round(sum(r["submitted"] is not None for r in records) / n, 3),
        "first_call_introspects": round(sum(bool(r["first_call_introspects"]) for r in records) / n, 3),
        "python_calls": mean("python_calls"),
        "failed_calls": mean("failed_calls"),
        "failed_call_share": round(sum(r["failed_calls"] for r in records) / calls, 3),
        "missing_attribute_errors": mean("missing_attribute_errors"),
        "repeated_calls": mean("repeated_calls"),
        "introspection_calls": mean("introspection_calls"),
        "turns": mean("turns"),
        "prompt_tokens": mean("prompt_tokens"),
        "completion_tokens": mean("completion_tokens"),
        "ends": dict(collections.Counter(r["end"].split(":")[0] for r in records)),
        "top_errors": dict(errors.most_common(6)),
    }


def rate(records: list[dict]) -> float | None:
    return round(sum(r["success"] for r in records) / len(records), 3) if records else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), default="bare")
    parser.add_argument("--seeds", default="1000:1100", help="start:end of the instance seeds, end excluded")
    parser.add_argument("--suite", choices=sorted(suites.SUITES), default="lib", help="which tasks: see suites.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url", default="https://api.mistral.ai/v1")
    parser.add_argument("--api-key-env", default="MISTRAL_API_KEY")
    parser.add_argument("--backend", choices=["docker", "baseten", "local"], default="docker")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--sample-seed", type=int, default=0)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--seed-file", help="run only the seeds listed in this file (one per line) that lie in --seeds")
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    key = lambda r: (r["id"], r["model"], r["condition"])
    done = [json.loads(line) for line in out.read_text().splitlines() if line.strip()] if out.exists() else []
    mine = [r for r in done if r["model"] == args.model and r["condition"] == args.condition]
    if not args.summary_only:
        api_key = os.environ.get(args.api_key_env, "")
        if not api_key:
            sys.exit(f"{args.api_key_env} is not set")
        start, end = map(int, args.seeds.split(":"))
        finished = {key(r) for r in mine if not r["end"].startswith("model_error")}
        prefix = {"lib": "s", "known": "k", "mix": "t", "heldout": "h", "final": "f", "real": "p", "real-train": "q", "real-train2": "u", "real-train3": "w", "real-test": "z", "real-test2": "y", "real-train4": "x", "real-dev2": "d", "real-train5": "m", "real-dev3": "e", "broad": "b", "wide": "w", "renamed": "r", "renamed-train": "r"}[args.suite]
        todo = [s for s in range(start, end) if (f"{prefix}{s}", args.model, args.condition) not in finished]
        if args.seed_file:
            wanted = {int(line) for line in Path(args.seed_file).read_text().split()}
            todo = [s for s in todo if s in wanted]
        lock = threading.Lock()

        def work(seed: int) -> dict:
            return run_episode(
                suites.make_instance(args.suite, seed), model=args.model, base_url=args.base_url, api_key=api_key,
                condition=args.condition, backend=args.backend, max_turns=args.max_turns,
                temperature=args.temperature, seed=args.sample_seed,
            )

        with ThreadPoolExecutor(args.concurrency) as pool, out.open("a") as sink:
            futures = {pool.submit(work, seed): seed for seed in todo}
            for count, future in enumerate(as_completed(futures), start=1):
                try:
                    record = future.result()
                except Exception as error:  # a sandbox failure: report it, keep the run going
                    print(f"seed {futures[future]}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                    continue
                with lock:
                    sink.write(json.dumps(record) + "\n")
                    sink.flush()
                mine.append(record)
                print(f"[{count}/{len(todo)}] {record['id']} success={record['success']} calls={record['python_calls']} failed={record['failed_calls']} end={record['end']}", flush=True)
    latest = {}
    for record in mine:
        latest[key(record)] = record
    scored = [r for r in latest.values() if not r["end"].startswith("model_error")]
    print(json.dumps({"model": args.model, "condition": args.condition, **summarize(scored)}, indent=1))


if __name__ == "__main__":
    main()
