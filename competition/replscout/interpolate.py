"""Weights between the base model and a fine-tuned one: base + alpha * (tuned - base), written as a model directory.

alpha 1 is the fine-tuned model and 0 the base. The fine-tuned model is a merged LoRA model, so this equals scaling
the adapter by alpha (WiSE-FT, Wortsman et al. 2022). Used to look for a point that keeps the new behaviour and
loses less of the base model's general abilities.

    python interpolate.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 --tuned <hub id> --alpha 0.7 --out /tmp/mix
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file, save_file


def fetch(model: str, **kwargs) -> Path:
    """A local model directory as it is, a Hub id downloaded."""
    return Path(model) if Path(model).is_dir() else Path(snapshot_download(model, **kwargs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--tuned", required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--extra", help="a model fine-tuned further from --tuned (an RL run): its own change is added")
    parser.add_argument("--beta", type=float, default=0.0, help="weight of (extra - tuned), task arithmetic on top of the interpolation")
    args = parser.parse_args()
    base_dir = fetch(args.base, allow_patterns=["*.safetensors"])
    tuned_dir = fetch(args.tuned)
    extra = {}
    if args.extra and args.beta:
        for shard in sorted(fetch(args.extra, allow_patterns=["*.safetensors"]).glob("*.safetensors")):
            extra.update(load_file(shard))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = {}
    for shard in sorted(base_dir.glob("*.safetensors")):
        base.update(load_file(shard))
    changed = same = missing = 0
    for path in sorted(tuned_dir.iterdir()):
        if path.is_dir():
            continue
        if path.suffix != ".safetensors":
            shutil.copy(path, out / path.name)
            continue
        tuned = load_file(path)
        for name, tensor in tuned.items():
            if name not in base or base[name].shape != tensor.shape:
                missing += 1
                continue
            if torch.equal(base[name], tensor):
                same += 1
                continue
            b = base[name].float()
            merged = b + args.alpha * (tensor.float() - b)
            if name in extra:
                merged = merged + args.beta * (extra[name].float() - tensor.float())
            tuned[name] = merged.to(tensor.dtype)
            changed += 1
        save_file(tuned, out / path.name, metadata={"format": "pt"})
    print(f"interpolated {changed} tensors, {same} equal to the base, {missing} not in the base -> {out}")


if __name__ == "__main__":
    main()
