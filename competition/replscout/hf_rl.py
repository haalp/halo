"""Online RL on Hugging Face Jobs: a vLLM rollout server and the Halo trainer as two jobs in one network group.

    python hf_rl.py --name rl1 --repo haalp/replscout-8b-v26 [--max-steps 2 for a dry run] [--timeout 5h]

The server job serves the starting model with the flags Halo's weight sync needs; the trainer job installs the
package environments the real-package tasks need (as hf_job.py does), runs grpo_env_launch.py with
grpo_ministral8b.yaml, merges the LoRA adapter into the starting model, uploads it (private) and stops the server.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex

import hf_job

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SETS = ["replscout-realtrain:1", "replscout-realtrain2:1", "replscout-realtrain3:1", "replscout-realgen:1"]


def server_command(model: str) -> list[str]:
    return ["vllm", "serve", model, "--port", "8000", "--dtype", "bfloat16", "--max-model-len", "12288",
            "--weight-transfer-config", '{"backend":"nccl"}', "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
            "--enable-auto-tool-choice", "--tool-call-parser", "mistral"]


def trainer_script(name: str, repo: str, max_steps: int, server_job: str, config: str = "grpo_ministral8b.yaml") -> str:
    envs = []
    for image in SETS:
        requirements = hf_job.ENVIRONMENTS[image]
        var = "REPLSCOUT_PYTHON_" + "".join(c if c.isalnum() else "_" for c in image)
        env_dir = f"/opt/env-{image.split(':')[0]}"
        envs.append(f"( uv venv -q {env_dir} --python python3 && ( uv pip install -q --python {env_dir}/bin/python -r {requirements} "
                    f"|| uv pip install -q --no-deps --python {env_dir}/bin/python -r {requirements} ) && echo installed {requirements} "
                    f"|| echo FAILED {requirements} ) & PIDS=\"$PIDS $!\"")
        envs.append(f"export {var}={env_dir}/bin/python")
    steps = f"--max_steps={max_steps}" if max_steps > 0 else ""
    upload = "" if max_steps > 0 else (
        f"python3 -c \"from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{repo}', repo_type='model', private=True, exist_ok=True); "
        f"print(a.upload_folder(folder_path='/tmp/merged', repo_id='{repo}', repo_type='model', commit_message='Halo environmental GRPO ({config})').commit_url)\"")
    return "\n".join([
        "set -u; PIDS=''",
        "pip install -q uv",
        "python3 -c \"from huggingface_hub import snapshot_download as s; s('haalp/replscout-code', repo_type='dataset', local_dir='/code')\" > /dev/null",
        "cd /code",
        *envs,
        "wait $PIDS",
        "export SERVER=\"http://${HF_NETWORK_GROUP_PREFIX}vllm:8000\"",
        "echo server $SERVER",
        "for i in $(seq 1 120); do python3 -c \"import os,urllib.request as u; u.urlopen(os.environ['SERVER']+'/health', timeout=5)\" 2>/dev/null && break; sleep 10; done",
        f"sed -e \"s#^rollout_server_url: .*#rollout_server_url: \\\"$SERVER\\\"#\" /code/{config} > /tmp/grpo.yaml",
        "grep -n rollout_server_url /tmp/grpo.yaml",
        "cd /workspace",
        f"PYTHONPATH=/code:/workspace PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DIST_NCCL_TIMEOUT_MINUTES=60 "
        f"torchrun --nproc_per_node=1 /code/grpo_env_launch.py /tmp/grpo.yaml {steps} 2>&1 | tr '\\r' '\\n' | grep -vE '^$|AddedToken'",
        "CK=$(ls -d /tmp/grpo/checkpoint-* 2>/dev/null | sort -V | tail -1); echo adapter $CK; ls $CK 2>/dev/null | head",
        # the adapter first: it is small, and a failed upload of the merged model then loses no training
        "" if max_steps > 0 else (
            f"[ -n \"$CK\" ] && python3 -c \"import sys; from huggingface_hub import HfApi; a=HfApi(); a.create_repo('{repo}-lora', repo_type='model', private=True, exist_ok=True); "
            f"print(a.upload_folder(folder_path=sys.argv[1], repo_id='{repo}-lora', repo_type='model', commit_message='LoRA adapter (Halo environmental GRPO)').commit_url)\" $CK"),
        "[ -n \"$CK\" ] && python scripts/after_training/merge_peft_adapters.py --adapter_dir $CK --output_dir /tmp/merged 2>&1 | tail -3",
        upload,
        f"python3 -c \"from huggingface_hub import HfApi; HfApi().cancel_job(job_id='{server_job}')\" || true",
        "echo RL_DONE",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--model", default="haalp/replscout-8b-v20")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--config", default="grpo_ministral8b.yaml", help="the GRPO config in this directory")
    parser.add_argument("--timeout", default="5h")
    parser.add_argument("--server-flavor", default="rtx-pro-6000")
    parser.add_argument("--trainer-flavor", default="h200")
    args = parser.parse_args()
    from huggingface_hub import run_job

    group = f"replscout-{args.name}"
    token = {"HF_TOKEN": os.environ["HF_TOKEN"]}
    server = run_job(image=hf_job.VLLM_IMAGE, command=server_command(args.model), flavor=args.server_flavor,
                     timeout=args.timeout, secrets=token, env={"VLLM_SERVER_DEV_MODE": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"},
                     network_group=group, network_aliases=["vllm"])
    trainer = run_job(image=TRAIN_IMAGE, command=["bash", "-c", trainer_script(args.name, args.repo, args.max_steps, server.id, args.config)],
                      flavor=args.trainer_flavor, timeout=args.timeout, secrets=token,
                      env={"HF_HUB_ENABLE_HF_TRANSFER": "0"}, network_group=group, network_aliases=["trainer"])
    print(json.dumps({"server": server.id, "trainer": trainer.id, "group": group}))


if __name__ == "__main__":
    main()
