"""Modal jobs of the replscout submission, all on the public Halo 1.3.0 image.

    modal run modal_app.py::check --size 3b            # how the rows render and which tokens train (CPU)
    modal run --detach modal_app.py::train --size 3b   # LoRA SFT with Halo on one H100
    modal run modal_app.py::merge --size 3b --run v1   # fold the adapter into the base weights
    modal run --detach modal_app.py::serve --model replscout-3b-v1   # vLLM endpoint for run_eval.py

Needs the Modal secrets `huggingface-secret` (HF_TOKEN) and `replscout-vllm` (VLLM_API_KEY), and the
dataset repo named in DATASET.
"""

from pathlib import Path

import modal

app = modal.App("replscout")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",  # whitehalo then runs Halo directly and asks for no Docker daemon
        }
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secrets = [modal.Secret.from_name("huggingface-secret")]

MODELS = {
    "3b": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
    "8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
}
DATASET = "percivalry/replscout-sft"
# The language model's projections only; a plain name list would also adapt the Pixtral vision tower.
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
MARKER = "[/INST]"


def prepare_dirs() -> None:
    import os

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    # whitehalo picks the largest mount as scratch; Modal now mounts a read-only debug shell, so name /tmp instead.
    os.environ["HALO_SCRATCH"] = "/tmp"
    os.chdir("/workspace")


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=1800, cpu=4, memory=16384)
def check(size: str = "3b", show: int = 2, sample: int = 1500) -> None:
    """Render rows with the model's chat template, print the spans Halo trains on, and report token lengths."""
    import json

    prepare_dirs()
    from datasets import load_dataset
    from halo.data.completion_spans import resolve_completion_spans, resolve_span_bounds
    from halo.data.turn_markers import tokenize_response_template
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODELS[size])
    rows = load_dataset(DATASET, split="train")
    eos = frozenset({tokenizer.eos_token_id})
    marker = tokenize_response_template(MARKER, tokenizer)
    bounds = resolve_span_bounds(tokenizer, MARKER, eos)
    print("span bounds:", bounds, "| eos:", tokenizer.eos_token, "| marker ids:", marker)
    lengths, span_counts, assistant_turns = [], [], []
    for index, row in enumerate(rows):
        if index >= sample:
            break
        messages, tools = json.loads(row["messages"]), json.loads(row["tools"])
        text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        starts, ends = resolve_completion_spans(ids, marker, eos, include_marker=False, span_bounds=bounds)
        lengths.append(len(ids))
        span_counts.append(sum(1 for end in ends if end >= 0))
        assistant_turns.append(sum(1 for m in messages if m["role"] == "assistant"))
        if index < show:
            print("=" * 100)
            print("RENDERED (first 2500 characters):")
            print(text[:2500])
            for start, end in zip(starts, ends):
                print("-" * 60)
                print(f"TRAINED SPAN tokens {start}..{end}:", repr(tokenizer.decode(ids[start : end + 1])[:400]))
    lengths.sort()
    matched = sum(1 for spans, turns in zip(span_counts, assistant_turns) if spans == turns)
    print("=" * 100)
    print(f"rows checked: {len(lengths)}; tokens: median {lengths[len(lengths) // 2]}, p95 {lengths[int(len(lengths) * 0.95)]}, max {lengths[-1]}")
    print(f"rows whose trained spans equal their assistant turns: {matched}/{len(lengths)}")


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=secrets, timeout=4 * 3600)
def train(
    size: str = "3b", run: str = "v1", epochs: float = 2.0, max_steps: int = -1, max_length: int = 4096,
    dataset: str = DATASET, last_turn_only: bool = False,
) -> int:
    """LoRA SFT on the expert trajectories; the adapter is saved on the volume.

    `last_turn_only` is for a dataset with one row per assistant turn: only the turn a row ends on trains,
    so a row may hold a wrong call earlier on as context without teaching it.
    """
    prepare_dirs()
    import whitehalo as wh

    entries = {
        "conversation_field": "messages",
        "tools_field": "tools",
        "assistant_message_template": MARKER,
        "train_on_completions_only": True,
        "train_on_last_assistant_only": last_turn_only,
        "use_liger_kernel": False,
        "use_peft": True,
        "lora_r": 64,
        "lora_alpha": 128,
        "lora_target_modules": LORA_TARGETS,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 20,
        "num_train_epochs": epochs,
        "max_steps": max_steps,
        "max_length": max_length,
        "packing": False,
        "test_size": 0.02,
        "eval_strategy": "steps",
        "eval_steps": 100,
        "save_strategy": "epoch",
        "save_total_limit": 3,
        "save_only_model": True,
        "logging_steps": 5,
        "logging_first_step": True,
        "dataloader_num_workers": 4,
        "report_to": "none",
        "seed": 0,
    }
    config = wh.InlineConfig(
        model_name_or_path=MODELS[size],
        output_dir=Path(f"/mnt/halo/checkpoints/replscout-{size}-{run}"),
        dataset=(f"{dataset}@train",),
        extra=tuple(wh.ConfigEntry(key=key, value=value) for key, value in entries.items()),
    )
    result = wh.sft(config)
    volume.commit()
    return result.returncode


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=3600, cpu=8, memory=65536)
def merge(size: str = "3b", run: str = "v1", checkpoint: str = "") -> int:
    """Fold a run's LoRA adapter into the base model with Halo's merge tool; writes /mnt/halo/merged/<name>."""
    import subprocess

    prepare_dirs()
    adapter = Path(f"/mnt/halo/checkpoints/replscout-{size}-{run}") / checkpoint
    name = f"replscout-{size}-{run}" + (f"-{checkpoint}" if checkpoint else "")
    output = Path("/mnt/halo/merged") / name
    print("adapter files:", sorted(p.name for p in adapter.iterdir()))
    code = subprocess.run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter), "--output_dir", str(output)]
    ).returncode
    if code == 0:
        print("merged files:", sorted(p.name for p in output.iterdir()))
    volume.commit()
    return code


# The official image ships the CUDA toolkit that vLLM's sampling kernels compile against at start.
vllm_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.32.0",
        # Modal looks for `python`; the image only has `python3`.
        setup_dockerfile_commands=['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'],
    )
    .entrypoint([])
    .env({"HF_HOME": "/mnt/halo/hf"})
)


@app.function(
    image=vllm_image,
    gpu="L40S",
    volumes={"/mnt/halo": volume},
    secrets=[*secrets, modal.Secret.from_name("replscout-vllm")],
    timeout=3 * 3600,
)
def serve(model: str, minutes: int = 90, max_model_len: int = 12288) -> None:
    """Serve a merged model of the volume (its directory name) or a Hub model with vLLM, behind a Modal tunnel.

    Prints the address for run_eval.py's --base-url and stops after `minutes`, or when the app is stopped.
    """
    import os
    import subprocess
    import time
    import urllib.request

    local = Path("/mnt/halo/merged") / model
    target = str(local) if local.exists() else model
    command = [
        "vllm", "serve", target, "--served-model-name", "replscout", "--host", "0.0.0.0", "--port", "8000",
        "--api-key", os.environ["VLLM_API_KEY"], "--max-model-len", str(max_model_len), "--dtype", "bfloat16",
        "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
    ]
    print("vLLM launch:", " ".join(part if part != os.environ["VLLM_API_KEY"] else "$VLLM_API_KEY" for part in command))
    server = subprocess.Popen(command)
    with modal.forward(8000) as tunnel:
        print(f"REPLSCOUT_URL {tunnel.url}/v1", flush=True)
        deadline = time.time() + minutes * 60
        ready = False
        while time.time() < deadline and server.poll() is None:
            if not ready:
                try:
                    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                    ready = True
                    print("REPLSCOUT_READY", flush=True)
                except OSError:
                    pass
            time.sleep(5)
    server.terminate()


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=3 * 3600, cpu=4, memory=16384)
def upload(model: str, repo: str, private: bool = True) -> str:
    """Upload a merged model of the volume to a Hugging Face model repo (created private unless told otherwise)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=private, exist_ok=True)
    commit = api.upload_folder(folder_path=f"/mnt/halo/merged/{model}", repo_id=repo, repo_type="model",
                               commit_message=f"{model}: merged LoRA weights (Halo SFT)")
    print(commit.commit_url)
    return commit.oid


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=secrets, timeout=3600, cpu=8, memory=65536)
def merge_scaled(size: str = "8b", run: str = "v10", checkpoint: str = "", scale: float = 0.5) -> int:
    """Merge a run's LoRA adapter at a fraction of its strength (WiSE-FT style interpolation between the base model
    and the fine-tuned one): the adapter's lora_alpha is multiplied by `scale` in a copy, then merged as usual."""
    import json
    import shutil
    import subprocess

    prepare_dirs()
    adapter = Path(f"/mnt/halo/checkpoints/replscout-{size}-{run}") / checkpoint
    scaled = Path(f"/mnt/halo/checkpoints/replscout-{size}-{run}-x{int(scale * 100)}") / checkpoint
    if scaled.exists():
        shutil.rmtree(scaled)
    shutil.copytree(adapter, scaled)
    config_path = scaled / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["lora_alpha"] = config["lora_alpha"] * scale
    if config.get("alpha_pattern"):
        config["alpha_pattern"] = {k: v * scale for k, v in config["alpha_pattern"].items()}
    config_path.write_text(json.dumps(config, indent=2))
    name = f"replscout-{size}-{run}-x{int(scale * 100)}" + (f"-{checkpoint}" if checkpoint else "")
    output = Path("/mnt/halo/merged") / name
    code = subprocess.run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(scaled), "--output_dir", str(output)]
    ).returncode
    print("merged:", name, "lora_alpha", config["lora_alpha"], "code", code)
    volume.commit()
    return code
