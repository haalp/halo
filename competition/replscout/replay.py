"""General replay rows: the base model's own answers to ordinary chat prompts, mixed into the training data.

Fine-tuning on the REPL task alone moved general scores a little (IFEval -2.9 and MMLU -2.0 for v15r). Mixing in
the untrained model's own answers to unrelated prompts keeps its general behaviour as a training target, the same
idea as self-distillation on the task (Yang et al. 2024) and as replay against forgetting. The prompts come from
sets that our general check (general_check.py) does not use:

  ultrachat   first user turn of HuggingFaceH4/ultrachat_200k, train_sft (MIT licence)
  gsm8k       openai/gsm8k, main, train split (MIT licence); general_check.py uses the test split

    python replay.py --base-url URL --out replay.jsonl [--ultrachat 800 --gsm8k 200]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROWS = "https://datasets-server.huggingface.co/rows?dataset={d}&config={c}&split={s}&offset={o}&length=100"


def _get(url: str) -> dict:
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(5 * (attempt + 1))
        except OSError:  # a timeout or a dropped connection
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"rate limited: {url}")


def rows(dataset: str, config: str, split: str, n: int, start: int = 0) -> list[dict]:
    out = []
    for offset in range(start, start + n, 100):
        out += [r["row"] for r in _get(ROWS.format(d=dataset, c=config, s=split, o=offset))["rows"]]
        time.sleep(1)
    return out[:n]


CONSTRAINTS = [  # plain formatting requests, so that following such requests stays part of what is replayed
    "Answer in at most {n} words.", "Write your whole answer in lowercase letters.", "Give the answer as exactly {k} bullet points.",
    "Reply with valid JSON only.", "Do not use any commas in your answer.", "Finish your answer with the sentence: Let me know if you need more.",
    "Write at least {m} words.", "Put your whole answer inside double quotation marks.", "WRITE THE WHOLE ANSWER IN CAPITAL LETTERS.",
    "Use exactly {k} paragraphs.", "Start your answer with the word Certainly.", "Do not use the words very or really.",
]


def prompts(n_chat: int, n_math: int, n_constrained: int = 0) -> list[tuple[str, str]]:
    cache = f"/tmp/replay-prompts-{n_chat}-{n_math}-{n_constrained}.json"
    if os.path.exists(cache):
        return [tuple(x) for x in json.load(open(cache))]
    chat = [(f"replay-u{i}", r["prompt"]) for i, r in enumerate(rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", n_chat))]
    math = [(f"replay-g{i}", r["question"]) for i, r in enumerate(rows("openai/gsm8k", "main", "train", n_math))]
    rng = random.Random(0)
    extra = rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", n_constrained, start=n_chat + 100 - n_chat % 100) if n_constrained else []
    constrained = [(f"replay-c{i}", r["prompt"] + " " + rng.choice(CONSTRAINTS).format(n=rng.choice([40, 80, 120]), k=rng.choice([2, 3, 4]), m=rng.choice([150, 250])))
                   for i, r in enumerate(extra)]
    out = [(k, p) for k, p in chat + math + constrained if 0 < len(p) < 4000]
    json.dump(out, open(cache, "w"))
    return out


def ask(base_url: str, key: str, model: str, prompt: str) -> tuple[str, str]:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 1536}
    request = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as response:
        choice = json.load(response)["choices"][0]
    return choice["message"]["content"] or "", choice["finish_reason"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="replscout")
    parser.add_argument("--api-key-env", default="VLLM_API_KEY")
    parser.add_argument("--ultrachat", type=int, default=800)
    parser.add_argument("--gsm8k", type=int, default=200)
    parser.add_argument("--constrained", type=int, default=0, help="more chat prompts, each with one formatting request added")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    key = os.environ.get(args.api_key_env, "")
    todo = prompts(args.ultrachat, args.gsm8k, args.constrained)

    def work(item: tuple[str, str]) -> dict | None:
        name, prompt = item
        for attempt in range(3):
            try:
                text, finish = ask(args.base_url, key, args.model, prompt)
                break
            except Exception:  # a dropped or cut connection to the server: try again, then skip the prompt
                time.sleep(5)
        else:
            return None
        if finish != "stop" or not text.strip():  # a cut answer would teach the model to stop mid-sentence
            return None
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
        return {"id": name, "suite": "replay", "steps": 1, "kinds": "replay", "messages": json.dumps(messages), "tools": "[]"}

    done = set()
    if os.path.exists(args.out):  # resume: keep the rows already written
        done = {json.loads(line)["id"] for line in open(args.out) if line.strip()}
    kept = len(done)
    with ThreadPoolExecutor(args.concurrency) as pool, open(args.out, "a") as sink:
        for row in pool.map(work, [t for t in todo if t[0] not in done]):
            if row:
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                kept += 1
    print(f"{len(todo)} prompts -> {kept} rows -> {args.out}")


if __name__ == "__main__":
    main()
