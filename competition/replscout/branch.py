"""Groups for step-level offline GRPO: several next turns sampled from one state of an episode, each played out.

Offline GRPO in Halo trains on a prompt and a group of completions with rewards. A whole episode as the completion
would put the REPL's outputs into the loss, so the model would be pushed to write tool outputs. Here a completion is
one assistant turn and everything before it, the REPL outputs included, is the prompt, which takes no loss.

A state is an episode cut just before one of its assistant turns:
  submit   the turn that called `submit` (did the model check enough before answering?)
  error    the first turn after a python call that failed (how does it recover?)
From each state, `n` next turns are sampled at `--temperature`; each is played out to the end with the same model
(agent.run_episode with the state as prefix, the REPL rebuilt by running the prefix's code again), and scored:
  +1 submitted the right answer, -1 submitted a wrong one, -0.5 no answer within the step limit
The group is {prompt: the state, completions: [[next turn], ...], rewards}; a group whose rewards are all equal
teaches nothing and is dropped. Monte Carlo value of a step, as in VinePPO (Kazemnejad et al. 2024) and the
step-level preferences of Step-DPO (Lai et al. 2024).

    python branch.py --suite real-train3 --records episodes.jsonl --base-url URL --out groups.jsonl \\
        [--points submit,error --n 4 --temperature 0.8 --max-states 400 --concurrency 16 --backend local]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import suites
from agent import TOOLS, run_episode


def states(record: dict, points: set[str]) -> list[tuple[str, int]]:
    """(kind, index of the assistant message to branch at) for one recorded episode."""
    messages = record["messages"]
    out = []
    after_error = False
    for i, m in enumerate(messages):
        if m["role"] == "tool" and m.get("name") == "python" and ("Traceback" in (m.get("content") or "") or "Error" in (m.get("content") or "")[:200]):
            after_error = True
            continue
        if m["role"] != "assistant":
            continue
        names = [(c.get("function") or {}).get("name") for c in m.get("tool_calls") or []]
        if "submit" in points and "submit" in names:
            out.append(("submit", i))
        elif "error" in points and after_error:
            out.append(("error", i))
            after_error = False
            points = points - {"error"}  # the first recovery only
    return out


def reward(record: dict) -> float:
    if record["end"] == "submitted":
        return 1.0 if record["success"] else -1.0
    return -0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--suite", required=True)
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--model", default="replscout")
    parser.add_argument("--backend", default="docker")
    parser.add_argument("--points", default="submit,error")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-states", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env, "")
    points = set(args.points.split(","))

    candidates = []
    for path in args.records:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("end", "").startswith("model_error"):
                    continue
                for kind, index in states(record, points):
                    candidates.append((record, kind, index))
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    candidates = candidates[: args.max_states]
    print(f"{len(candidates)} states", file=sys.stderr)

    def play(state, k):
        record, kind, index = state
        seed = int(re.sub(r"\D", "", record["id"]))
        instance = suites.make_instance(args.suite, seed)
        out = run_episode(instance, model=args.model, base_url=args.base_url, api_key=key, condition=record["condition"],
                          backend=args.backend, temperature=args.temperature, seed=1000 * k + seed % 1000,
                          prefix=record["messages"][:index])
        return out

    lock = threading.Lock()
    groups: dict[int, list] = {}
    with ThreadPoolExecutor(args.concurrency) as pool, open(args.out, "a") as sink:
        futures = {pool.submit(play, state, k): (i, k) for i, state in enumerate(candidates) for k in range(args.n)}
        for future in as_completed(futures):
            i, k = futures[future]
            try:
                episode = future.result()
            except Exception as error:  # a sandbox failure loses one rollout, not the run
                print(f"state {i} rollout {k}: {type(error).__name__}: {error}", file=sys.stderr)
                episode = None
            with lock:
                groups.setdefault(i, []).append(episode)
                if len(groups[i]) < args.n:
                    continue
                done = [e for e in groups.pop(i) if e and len(e["messages"]) > e["prefix_messages"]]
                record, kind, index = candidates[i]
                rewards = [reward(e) for e in done]
                if len(done) < 2 or len(set(rewards)) < 2:
                    continue
                sink.write(json.dumps({
                    "id": f"{record['id']}-{kind}{index}", "kind": kind, "prompt": record["messages"][:index],
                    "completions": [[e["messages"][e["prefix_messages"]]] for e in done], "rewards": rewards,
                    "tools": json.dumps(TOOLS),
                }) + "\n")
                sink.flush()


if __name__ == "__main__":
    main()
