"""Train on Hugging Face Jobs: one H200 job runs Halo's SFT with sft_ministral8b.yaml, merges the adapter and uploads.

The same recipe as modal_app.py::train (the YAML holds the same keys), in Halo's public image, started the way the
Halo guide for Hugging Face Jobs does. The job:
  1. takes sft_ministral8b.yaml from the code snapshot (hf_job.py code) and points it at --dataset;
  2. runs `halo launch sft <yaml> -n 1`;
  3. merges the LoRA adapter into the base model with Halo's scripts/after_training/merge_peft_adapters.py;
  4. uploads the merged model to a private model repo.

    python hf_train.py --dataset haalp/replscout-sft20 --repo haalp/replscout-8b-v20 [--max-steps 5] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import os

from hf_job import owner

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def script(dataset: str, repo: str, max_steps: int, seed: int = 0, model: str = "", lr: float = 0.0) -> str:
    extra = ((f" --max_steps={max_steps}" if max_steps > 0 else "") + (f" --seed={seed}" if seed else "")
             + (f" --model_name_or_path={model}" if model else "") + (f" --learning_rate={lr}" if lr else ""))
    return "\n".join([
        "set -e",
        f"python3 -c \"from huggingface_hub import hf_hub_download as d; print(d('{owner()}/replscout-code', 'sft_ministral8b.yaml', repo_type='dataset', local_dir='/tmp/code'))\"",
        f"sed -e 's#^  - .*@train#  - {dataset}@train#' -e 's#^output_dir: .*#output_dir: /tmp/out#' /tmp/code/sft_ministral8b.yaml > /tmp/sft.yaml",
        "grep -n -A1 '^dataset' /tmp/sft.yaml",
        "cd /workspace",
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True halo launch sft /tmp/sft.yaml -n 1 -- --report_to=none{extra} 2>&1 | tr '\\r' '\\n' | grep -vE '^$' | awk 'NR%25==0 || /rror|Traceback|completed|checkpoint/'",
        "CK=$(ls -d /tmp/out/checkpoint-* | sort -V | tail -1); echo adapter $CK; ls $CK",
        # the adapter first: it is small, and a failed upload of the merged model then loses no training
        f"python3 -c \"import sys; from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{repo}-lora', repo_type='model', private=True, exist_ok=True); "
        f"print(a.upload_folder(folder_path=sys.argv[1], repo_id='{repo}-lora', repo_type='model', commit_message='LoRA adapter (Halo SFT)').commit_url)\" $CK",
        "python scripts/after_training/merge_peft_adapters.py --adapter_dir $CK --output_dir /tmp/merged 2>&1 | tail -3",
        f"python3 -c \"from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{repo}', repo_type='model', private=True, exist_ok=True); "
        f"print(a.upload_folder(folder_path='/tmp/merged', repo_id='{repo}', repo_type='model', commit_message='merged LoRA weights (Halo SFT)').commit_url)\"",
        "echo TRAIN_DONE",
    ][: None if max_steps <= 0 else -2] + (["ls /tmp/merged && echo DRY_RUN_DONE"] if max_steps > 0 else []))  # a dry run uploads nothing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--max-steps", type=int, default=-1, help="a few steps only, to check the path")
    parser.add_argument("--seed", type=int, default=0, help="the training seed (data order, LoRA init); the recipe's is 0")
    parser.add_argument("--model", default="", help="start from this model instead of the recipe's base (continued training)")
    parser.add_argument("--lr", type=float, default=0.0, help="learning rate instead of the recipe's")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="3h")
    args = parser.parse_args()
    from huggingface_hub import run_job

    job = run_job(image=IMAGE, command=["bash", "-c", script(args.dataset, args.repo, args.max_steps, args.seed, args.model, args.lr)], flavor=args.flavor,
                  timeout=args.timeout, secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                  env={"HF_HOME": "/tmp/hf"})
    print(json.dumps({"id": job.id, "url": job.url, "repo": args.repo}))


if __name__ == "__main__":
    main()
