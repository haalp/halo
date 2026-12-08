"""A small check for general regressions: the same questions to the base model and to a fine-tuned one.

The judges run a general check for regressions on post-training submissions; this is our own, so that we know the
answer before they do. Two public test sets, fixed subsets, greedy decoding, no tools, one chat turn:

  gsm8k   grade-school maths word problems (openai/gsm8k, main, test, first N)       exact final number
  mmlu    multiple-choice knowledge questions over 57 subjects (cais/mmlu, all, test,
          N spread evenly over the split)                                           the letter A-D
  ifeval  instruction following (google/IFEval, train): the first N prompts whose
          instructions are all of ten kinds checked here by code (CHECKS)          every instruction met

    python general_check.py --base-url URL --out records.jsonl [--n 250]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = "https://datasets-server.huggingface.co/rows?dataset={d}&config={c}&split={s}&offset={o}&length={n}"


def _get(url: str) -> dict:
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"rate limited: {url}")


def fetch(dataset: str, config: str, offsets: list[int]) -> list[dict]:
    """The rows at the given offsets of the test split, read 100 at a time and cached under general/."""
    cache = HERE / "general" / f"{dataset.replace('/', '_')}-{config}-{len(offsets)}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    chunks: dict[int, list] = {}
    for offset in offsets:
        start = offset - offset % 100
        if start not in chunks:
            chunks[start] = [r["row"] for r in _get(ROWS.format(d=dataset, c=config, s="train" if dataset == "google/IFEval" else "test", o=start, n=100))["rows"]]
            time.sleep(1)
    rows = [chunks[o - o % 100][o % 100] for o in offsets if o % 100 < len(chunks[o - o % 100])]
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(rows))
    return rows


def _words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _relation(value: int, kw: dict, key: str) -> bool:
    return value < kw[key] if kw.get("relation") == "less than" else value >= kw[key]


CHECKS = {  # IFEval instruction id -> check of a response, after the definitions in the IFEval paper
    "punctuation:no_comma": lambda r, kw: "," not in r,
    "change_case:english_lowercase": lambda r, kw: r == r.lower() and any(c.isalpha() for c in r),
    "change_case:english_capital": lambda r, kw: r == r.upper() and any(c.isalpha() for c in r),
    "startend:end_checker": lambda r, kw: r.strip().endswith(kw["end_phrase"].strip()),
    "startend:quotation": lambda r, kw: len(r.strip()) > 1 and r.strip()[0] == '"' and r.strip()[-1] == '"',
    "keywords:existence": lambda r, kw: all(re.search(k, r, re.I) for k in kw["keywords"]),
    "keywords:forbidden_words": lambda r, kw: not any(re.search(r"\b" + k + r"\b", r, re.I) for k in kw["forbidden_words"]),
    "length_constraints:number_words": lambda r, kw: _relation(_words(r), kw, "num_words"),
    "detectable_format:number_bullet_lists": lambda r, kw: len(re.findall(r"^\s*[*-]\s", r, re.M)) == kw["num_bullets"],
    "detectable_format:json_format": lambda r, kw: _is_json(r),
}


def _is_json(text: str) -> bool:
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def items(n: int) -> list[dict]:
    out = []
    for i, row in enumerate(fetch("openai/gsm8k", "main", list(range(n)))):
        answer = row["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"gsm8k-{i}", "set": "gsm8k", "expected": answer,
                    "prompt": row["question"] + "\n\nSolve the problem step by step. End with a line of the form 'Answer: <number>'."})
    step = 14042 // n  # the size of the MMLU test split
    for i, row in enumerate(fetch("cais/mmlu", "all", [k * step for k in range(n)])):
        options = "\n".join(f"{letter}. {text}" for letter, text in zip("ABCD", row["choices"]))
        out.append({"id": f"mmlu-{i}", "set": "mmlu", "expected": "ABCD"[row["answer"]],
                    "prompt": f"{row['question']}\n\n{options}\n\nThink briefly, then end with a line of the form 'Answer: <letter>'."})
    pool = [r for r in fetch("google/IFEval", "default", list(range(541))) if all(i in CHECKS for i in r["instruction_id_list"])]
    for row in pool[:n]:
        out.append({"id": f"ifeval-{row['key']}", "set": "ifeval", "prompt": row["prompt"], "expected": "",
                    "checks": [[i, {k: v for k, v in kw.items() if v is not None}] for i, kw in zip(row["instruction_id_list"], row["kwargs"])]})
    return out


def grade(item: dict, text: str) -> bool:
    if item["set"] == "ifeval":
        return all(CHECKS[i](text, kw) for i, kw in item["checks"])
    found = re.findall(r"Answer:\s*\**\s*([^\n*]+)", text)
    if not found:
        return False
    given = found[-1].strip()
    if item["set"] == "mmlu":
        return given[:1].upper() == item["expected"]
    number = re.findall(r"-?\d+(?:\.\d+)?", given.replace(",", ""))
    return bool(number) and float(number[0]) == float(item["expected"])


def ask(base_url: str, key: str, model: str, prompt: str) -> str:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 1024}
    request = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["choices"][0]["message"]["content"] or ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="replscout")
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--n", type=int, default=250, help="questions per set")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env, "")
    todo = items(args.n)

    def work(item: dict) -> dict:
        text = ask(args.base_url, key, args.model, item["prompt"])
        return {**item, "output": text, "correct": grade(item, text)}

    with ThreadPoolExecutor(args.concurrency) as pool:
        records = list(pool.map(work, todo))
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in records))
    scores = {s: round(100 * sum(r["correct"] for r in records if r["set"] == s) / sum(r["set"] == s for r in records), 1) for s in ("gsm8k", "mmlu", "ifeval") if any(r["set"] == s for r in records)}
    print(json.dumps({"out": args.out, **scores}))


if __name__ == "__main__":
    main()
