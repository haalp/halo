"""Build the submitted model on Hugging Face Jobs, upload it (private), and score it once with Baseten sandboxes.

One GPU job: interpolate.py makes base + alpha * (v20 - base), the result is uploaded to --repo as a private model,
then judge_eval.py serves it with vLLM and runs one seed of the four test suites with every task's REPL in its own
Baseten sandbox. The records go to <owner>/replscout-runs/<name>.

    python hf_final.py --repo haalp/replscout-ministral-3-8b --name final-a75-baseten --seed 1
Needs HF_TOKEN and BASETEN_API_KEY in the environment (they are passed to the job as secrets).
"""

from __future__ import annotations

import argparse
import json
import os

from hf_job import BASE_MODEL, VLLM_IMAGE, owner


def script(tuned: str, alpha: float, repo: str, name: str, seed: int, concurrency: int) -> str:
    return "\n".join([
        "set -u",
        "mkdir -p /out /code && cd /code && pip install -q uv",
        f"python3 -c \"from huggingface_hub import snapshot_download as s; s('{owner()}/replscout-code', repo_type='dataset', local_dir='/code')\"",
        f"python3 interpolate.py --base {BASE_MODEL} --tuned {tuned} --alpha {alpha} --out /tmp/model 2>&1 | tail -2",
        f"python3 -c \"from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{repo}', private=True, exist_ok=True); "
        f"print(a.upload_folder(folder_path='/tmp/model', repo_id='{repo}', commit_message='base + {alpha} * (v20 - base)').commit_url)\"",
        f"python3 judge_eval.py --model /tmp/model --seed {seed} --backend baseten --concurrency {concurrency} "
        f"--out /out/judge-seed{seed} 2>&1 | tail -5 | tee /out/judge-seed{seed}.log",
        "python3 sandbox.py --sweep 2>&1 | tail -2",
        f"python3 -c \"from huggingface_hub import HfApi; HfApi().upload_folder(folder_path='/out', path_in_repo='{name}', "
        f"repo_id='{owner()}/replscout-runs', repo_type='dataset')\"",
        "echo done",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tuned", default=f"{owner()}/replscout-8b-v20")
    parser.add_argument("--alpha", type=float, default=0.75)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--concurrency", type=int, default=10, help="Baseten's default sandbox quota is 10")
    parser.add_argument("--flavor", default="rtx-pro-6000")
    parser.add_argument("--timeout", default="4h")
    args = parser.parse_args()
    from huggingface_hub import run_job

    job = run_job(image=VLLM_IMAGE, command=["bash", "-c", script(args.tuned, args.alpha, args.repo, args.name, args.seed, args.concurrency)],
                  flavor=args.flavor, timeout=args.timeout, env={"HF_HUB_ENABLE_HF_TRANSFER": "0"},
                  secrets={"HF_TOKEN": os.environ["HF_TOKEN"], "BASETEN_API_KEY": os.environ["BASETEN_API_KEY"]})
    print(json.dumps({"id": job.id, "url": job.url, "repo": args.repo, "name": args.name}))


if __name__ == "__main__":
    main()
