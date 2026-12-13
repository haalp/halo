"""Score one model on the four test suites, for one seed. The eval_command of submission.yaml.

    python3 competition/replscout/judge_eval.py --model <Hub ID or path> --seed 1      (seeds 1, 2, 3)

It starts `vllm serve` for the model on this machine (or uses --base-url), runs the four suites at the same time
against that server, prints one JSON line with the scores, and stops the server. Seed N picks the N-th block of
tasks of each suite (100 tasks per block of a generated suite, a third of the 280 real-package tasks), so seeds 1
to 3 are disjoint task sets; decoding is greedy.

  final     generated libraries of four kinds that no training row has          success
  heldout   generated libraries of three kinds that no training row has         success
  renamed   stdlib functions under random names; correct AND the renamed
            functions were really called                                        strict success
  real      17 real PyPI packages (35 task templates) that no training row
            uses (realtest2.py); correct AND the package was imported            strict success

Server: with --base-url or $VLLM_SERVER_URL the script uses a running server, started for example with
    vllm serve <model> --served-model-name replscout --max-model-len 12288 --dtype bfloat16 \
        --enable-auto-tool-choice --tool-call-parser mistral
(and --api-key-env naming the variable that holds its key, if it has one).

The model's code runs in a separate Python process per task (`--backend local`, the default here, because the
judges' container has no Docker) with a time limit per call; `--backend docker` isolates it in a container
without network; `--backend baseten` runs each task in a Baseten sandbox (needs BASETEN_API_KEY). The real packages need no installing: their pinned pure-Python wheels are in vendor/realtest2
and are unpacked once into ~/.cache/replscout (vendor.py); the answers were checked to be the same as with pip.
Needs: vllm on PATH and one GPU with 24 GB or more. Halo's trainer images have no vLLM: run it in Halo's vLLM
image of the same release, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, where every number was measured.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITES = {"final": 7000, "heldout": 3100, "renamed": 4100, "real": None}
TASKS = 100
REAL_BLOCKS = [(10000, 10093), (10093, 10186), (10186, 10280)]  # suite real-test2


def wait_ready(url: str, key: str, server: subprocess.Popen, limit: float = 1200) -> None:
    deadline = time.time() + limit
    while time.time() < deadline:
        if server.poll() is not None:
            sys.exit(f"vllm serve exited with code {server.returncode}")
        try:
            request = urllib.request.Request(f"{url}/models", headers={"Authorization": f"Bearer {key}"})
            with urllib.request.urlopen(request, timeout=5):
                return
        except OSError:
            time.sleep(5)
    sys.exit("vllm serve did not become ready in time")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="Hub ID or local path of the model to score")
    parser.add_argument("--seed", type=int, choices=[1, 2, 3], required=True)
    parser.add_argument("--base-url", default=os.environ.get("VLLM_SERVER_URL"),
                        help="use a running OpenAI-compatible server instead of starting vLLM (default: $VLLM_SERVER_URL)")
    parser.add_argument("--served-name", default="replscout", help="model name on that server")
    parser.add_argument("--api-key-env", default="VLLM_API_KEY", help="with --base-url: env var holding its key")
    parser.add_argument("--backend", choices=["local", "docker", "baseten"], default="local")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--tasks", type=int, default=TASKS, help=argparse.SUPPRESS)  # smaller, for a smoke test
    parser.add_argument("--suites", default=",".join(SUITES), help=argparse.SUPPRESS)  # a subset, for a smoke test
    parser.add_argument("--out", default=None, help="directory for the per-task records (default: a temp dir)")
    args = parser.parse_args()

    server = None
    if args.base_url:
        url, key_env = args.base_url.rstrip("/"), args.api_key_env
        url = url if url.endswith("/v1") else url + "/v1"
        os.environ.setdefault(key_env, "EMPTY")  # a server started without --api-key takes any key
    else:
        key, key_env = secrets.token_hex(16), "REPLSCOUT_JUDGE_KEY"
        os.environ[key_env] = key
        url = f"http://127.0.0.1:{args.port}/v1"
        server = subprocess.Popen([
            "vllm", "serve", args.model, "--served-model-name", args.served_name, "--host", "127.0.0.1",
            "--port", str(args.port), "--api-key", key, "--max-model-len", "12288", "--dtype", "bfloat16",
            "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
        ], stdout=subprocess.DEVNULL, stderr=sys.stderr)
        wait_ready(url, key, server)
    out = Path(args.out or tempfile.mkdtemp(prefix="replscout-judge-"))
    out.mkdir(parents=True, exist_ok=True)
    scores = {}

    def run_suite(suite: str) -> float:
        first = SUITES[suite]
        if suite == "real":
            start, end = REAL_BLOCKS[args.seed - 1]
            end = min(end, start + args.tasks)
        else:
            start = first + TASKS * (args.seed - 1)
            end = start + args.tasks
        path = out / f"{suite}-seed{args.seed}.jsonl"
        subprocess.run([
            sys.executable, str(HERE / "run_eval.py"), "--model", args.served_name, "--condition", "bare",
            "--suite", "real-test2" if suite == "real" else suite, "--seeds", f"{start}:{end}", "--base-url", url, "--api-key-env", key_env,
            "--backend", args.backend, "--concurrency", str(args.concurrency), "--out", str(path),
        ], check=True, stdout=subprocess.DEVNULL)
        records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        metric = "strict_success" if suite in ("renamed", "real") else "success"  # real: right AND the package was imported
        return round(100 * sum(bool(r.get(metric)) for r in records) / max(len(records), 1), 1)

    try:
        chosen = [suite for suite in SUITES if suite in args.suites.split(",")]
        with ThreadPoolExecutor(max_workers=len(chosen)) as pool:  # the suites share the server, so they run at once
            for suite, score in zip(chosen, pool.map(run_suite, chosen), strict=True):
                scores[suite] = score
    finally:
        if server:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
    scores["mean"] = round(sum(scores.values()) / len(scores), 1)
    print(json.dumps({"model": args.model, "seed": args.seed, "tasks_per_suite": args.tasks, "scores": scores, "records": str(out)}))


if __name__ == "__main__":
    main()
