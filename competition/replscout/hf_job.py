"""Serve a model and run episodes on Hugging Face Jobs: one GPU job holds vLLM, the package environments and the REPLs.

On a laptop the REPLs run in Docker, a few dozen at a time, over a connection that can drop. Here one job does all
of it: it downloads this directory (a private Hub dataset), installs each real-package set into its own virtual
environment, starts `vllm serve` for the model, and runs run_eval.py with the local backend: every task's REPL is a
separate Python process of the environment its package set needs (REPLSCOUT_PYTHON_<image> in sandbox.py). The
model's code runs only inside this throwaway job container. The records are uploaded to a private Hub dataset.

    python hf_job.py code                              # upload this directory to <owner>/replscout-code (private)
    python hf_job.py run --model <hub id> --name NAME --flavor rtx-pro-6000 \\
        --eval "real 8000:8234" --eval "real-test 9000:9270 --temperature 0.7 --sample-seed 3" ...
    python hf_job.py fetch --name NAME                 # download the records to ~/halo-runs/hf/NAME

Each --eval is "<suite> <start:end> [more run_eval.py options]"; each --raw is a command run in /code once the server
is up, with {url} and {out} filled in (the server's key is in $REPLSCOUT_KEY). The job runs them all in parallel.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"  # the 1.3.0 vLLM image the competition pins
ENVIRONMENTS = {  # image name in the task files -> requirements file installed into its own environment
    "replscout-real:1": "realpkg_requirements.txt",
    "replscout-realtrain:1": "realtrain_requirements.txt",
    "replscout-realtrain2:1": "realtrain2_requirements.txt",
    "replscout-realtrain3:1": "realtrain3_requirements.txt",
    "replscout-realtest:1": "realtest_requirements.txt",
    "replscout-realgen:1": "realgen_requirements.txt",
    "replscout-realtest2:1": "realtest2_requirements.txt",  # elsewhere from the wheels in vendor/ (vendor.py)
}


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def owner() -> str:
    return os.environ.get("REPLSCOUT_HF_OWNER") or _api().whoami()["name"]


def upload_code() -> None:
    api = _api()
    repo = f"{owner()}/replscout-code"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(HERE), repo_id=repo, repo_type="dataset", commit_message="code snapshot",
                      ignore_patterns=["__pycache__/*", "*.pyc", "realgen/*", ".env", "vendor/*"], delete_patterns=["*.py"])
    print(repo)


def job_script(model: str, name: str, evals: list[str], concurrency: int, max_model_len: int, raw: list[str] = (),
               alpha: float | None = None) -> str:
    env_lines = []
    for image, requirements in ENVIRONMENTS.items():
        var = "REPLSCOUT_PYTHON_" + "".join(c if c.isalnum() else "_" for c in image)
        env_dir = f"/opt/env-{image.split(':')[0]}"
        env_lines.append(
            # a file that is a full `pip freeze` may not resolve as a set: then install exactly what it lists
            f"( [ -f {requirements} ] && uv venv -q {env_dir} --python python3 && ( uv pip install -q --python "
            f"{env_dir}/bin/python -r {requirements} || uv pip install -q --no-deps --python {env_dir}/bin/python "
            f"-r {requirements} ) && echo installed {requirements} || echo FAILED {requirements} ) & PIDS=\"$PIDS $!\"")
        env_lines.append(f"export {var}={env_dir}/bin/python")
    runs = []
    for i, spec in enumerate(evals):
        suite, seeds, *rest = shlex.split(spec)
        out = f"/out/{i:02d}-{suite}-{seeds.replace(':', '-')}.jsonl"
        runs.append(
            f"python3 run_eval.py --model replscout --suite {suite} --seeds {seeds} --base-url http://127.0.0.1:8000/v1 "
            f"--api-key-env REPLSCOUT_KEY --backend local --concurrency {concurrency} --out {out} {shlex.join(rest)} "
            f"> {out}.log 2>&1 & RUNS=\"$RUNS $!\"")
    for i, command in enumerate(raw):  # any other command, e.g. branch.py; {url} and {out} are filled in
        command = command.format(url="http://127.0.0.1:8000/v1", out=f"/out/raw{i:02d}")
        runs.append(f"REPLSCOUT_KEY_ENV=REPLSCOUT_KEY {command} > /out/raw{i:02d}.log 2>&1 & RUNS=\"$RUNS $!\"")
    mix = []
    if alpha is not None:  # serve base + alpha * (model - base) instead of the model itself (interpolate.py)
        extra = os.environ.get("REPLSCOUT_MIX_EXTRA", "")  # "<hub id>:<beta>": add beta * (that model - model) (interpolate.py)
        add = f" --extra {extra.rsplit(':', 1)[0]} --beta {extra.rsplit(':', 1)[1]}" if extra else ""
        mix = [f"python3 interpolate.py --base {BASE_MODEL} --tuned {shlex.quote(model)} --alpha {alpha}{add} --out /tmp/mix 2>&1 | tail -2"]
        model = "/tmp/mix"
    return "\n".join([
        "set -u; PIDS=''; RUNS=''",
        "export REPLSCOUT_KEY=$(python3 -c 'import secrets;print(secrets.token_hex(16))')",
        "mkdir -p /out /code && cd /code && pip install -q uv",
        f"python3 -c \"from huggingface_hub import snapshot_download as s; s('{owner()}/replscout-code', repo_type='dataset', local_dir='/code')\"",
        *env_lines,
        *mix,
        f"vllm serve {shlex.quote(model)} --served-model-name replscout --host 127.0.0.1 --port 8000 --api-key $REPLSCOUT_KEY "
        f"--max-model-len {max_model_len} --dtype bfloat16 --enable-auto-tool-choice --tool-call-parser mistral 2>&1 | tee /out/vllm.log &",
        # no curl in the image: ask the server with Python
        "for i in $(seq 1 180); do python3 -c \"import os,urllib.request as u; u.urlopen(u.Request('http://127.0.0.1:8000/v1/models', headers={'Authorization': 'Bearer '+os.environ['REPLSCOUT_KEY']}), timeout=5)\" 2>/dev/null && break; sleep 10; done",
        "wait $PIDS",  # the environment installs; the server keeps running
        "echo server ready",
        *runs,
        "wait $RUNS; sleep 5",
        f"python3 -c \"from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{owner()}/replscout-runs', repo_type='dataset', private=True, exist_ok=True); "
        f"a.upload_folder(folder_path='/out', path_in_repo='{name}', repo_id='{owner()}/replscout-runs', repo_type='dataset')\"",
        "echo done",
    ])


def run(args) -> None:
    from huggingface_hub import run_job

    script = job_script(args.model, args.name, args.eval or [], args.concurrency, args.max_model_len, args.raw or [], args.alpha)
    job = run_job(image=VLLM_IMAGE, command=["bash", "-c", script], flavor=args.flavor, timeout=args.timeout,
                  secrets={"HF_TOKEN": os.environ["HF_TOKEN"], **{name: os.environ[name] for name in args.secret or []}},
                  env={"HF_HUB_ENABLE_HF_TRANSFER": "0"})
    print(json.dumps({"id": job.id, "url": job.url, "name": args.name}))


def fetch(args) -> None:
    from huggingface_hub import snapshot_download

    target = Path.home() / "halo-runs" / "hf"
    snapshot_download(f"{owner()}/replscout-runs", repo_type="dataset", allow_patterns=[f"{args.name}/*"], local_dir=str(target))
    print(target / args.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("code")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, help="Hub id of the model to serve")
    r.add_argument("--name", required=True)
    r.add_argument("--eval", action="append")
    r.add_argument("--raw", action="append", help="another command to run in /code once the server is up; {url} and {out} are filled in")
    r.add_argument("--flavor", default="rtx-pro-6000")
    r.add_argument("--timeout", default="3h")
    r.add_argument("--concurrency", type=int, default=24)
    r.add_argument("--max-model-len", type=int, default=12288)
    r.add_argument("--alpha", type=float, help="serve the interpolation base + alpha * (model - base) (interpolate.py)")
    r.add_argument("--secret", action="append", help="name of an environment variable to pass to the job as a secret")
    f = sub.add_parser("fetch")
    f.add_argument("--name", required=True)
    args = parser.parse_args()
    {"code": lambda a: upload_code(), "run": run, "fetch": fetch}[args.command](args)


if __name__ == "__main__":
    main()
