"""Does replscout training cost general coding? HumanEval (164) and MBPP sanitized test (257), pass@1, greedy.

    python code_check.py --base-url URL --api-key-env KEY --out records.jsonl

One chat turn without tools: the model writes the function in a ```python block; the block runs with the set's
tests in a fresh interpreter (15 s limit, no network variables, a temporary working directory).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from general_check import ask

PROMPT = ("Complete the following Python function. Answer with the whole function, with any imports it needs, in "
          "one ```python block.\n\n```python\n{code}```")
MBPP_PROMPT = ("{text}\nWrite it as a Python function named `{name}`, with any imports it needs, in one ```python block. "
               "It must pass tests such as:\n```python\n{test}\n```")


def items() -> list[dict]:
    out = []
    path = hf_hub_download("openai/openai_humaneval", "openai_humaneval/test-00000-of-00001.parquet", repo_type="dataset")
    for row in pd.read_parquet(path).to_dict("records"):
        out.append({"id": row["task_id"], "set": "humaneval", "prompt": PROMPT.format(code=row["prompt"]),
                    "tests": f"{row['test']}\ncheck({row['entry_point']})\n"})
    path = hf_hub_download("google-research-datasets/mbpp", "sanitized/test-00000-of-00001.parquet", repo_type="dataset")
    for row in pd.read_parquet(path).to_dict("records"):
        name = re.search(r"assert\s+(?:not\s+)?\(?\s*(?:math\.isclose\(|set\()?\s*(\w+)\s*\(", row["test_list"][0])
        out.append({"id": f"mbpp-{row['task_id']}", "set": "mbpp",
                    "prompt": MBPP_PROMPT.format(text=row["prompt"], name=name.group(1) if name else "solution", test=row["test_list"][0]),
                    "tests": "\n".join(list(row["test_imports"]) + list(row["test_list"])) + "\n"})
    return out


def extract(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else text


def passes(code: str, tests: str) -> bool:
    with tempfile.TemporaryDirectory() as work:
        program = Path(work) / "program.py"
        program.write_text(code + "\n\n" + tests)
        try:
            done = subprocess.run([sys.executable, str(program)], cwd=work, capture_output=True, timeout=15,
                                  env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": work})
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="replscout")
    parser.add_argument("--api-key-env", default="REPLSCOUT_KEY")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env, "")

    def work(item: dict) -> dict:
        text = ask(args.base_url, key, args.model, item["prompt"])
        return {**item, "output": text, "correct": passes(extract(text), item["tests"])}

    with ThreadPoolExecutor(args.concurrency) as pool:
        records = list(pool.map(work, items()))
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in records))
    scores = {s: round(100 * sum(r["correct"] for r in records if r["set"] == s) / sum(r["set"] == s for r in records), 1) for s in ("humaneval", "mbpp")}
    print(json.dumps({"out": args.out, **scores}))


if __name__ == "__main__":
    main()
