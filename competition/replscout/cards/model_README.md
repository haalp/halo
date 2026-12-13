---
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
license: apache-2.0
library_name: transformers
tags:
  - halo
  - tool-use
  - code
datasets:
  - haalp/replscout-sft20
---

# replscout-ministral-3-8b

Made for the **White Circle Halo Competition** (track `ft-mistral`). Writeup and explainer:
[huggingface.co/spaces/haalp/replscout](https://huggingface.co/spaces/haalp/replscout). Post-trained with
[Halo](https://github.com/whitecircle/halo) to explore an unfamiliar Python library in a REPL before using it.

Ministral 3 8B Instruct in two stages. Stage 1: LoRA SFT on 16,170 REPL episodes (`haalp/replscout-sft20`), merged,
then interpolated with the base: a75 = base + 0.75 × (fine-tuned − base). Stage 2: LoRA SFT from a75 on its own
shortest successful episodes on real-package training tasks plus as many stage-1 rows (`haalp/replscout-sft30`),
merged. The repository's history keeps a75 in its earlier commits. Code, recipe and evaluation:
[`competition/replscout/`](https://github.com/haalp/halo/tree/work/competition/replscout) in the team's public fork of Halo.

## Use

Serve with vLLM and give it two tools, `python` (a persistent REPL) and `submit(answer)`:

```bash
vllm serve haalp/replscout-ministral-3-8b --max-model-len 12288 --dtype bfloat16 \
    --enable-auto-tool-choice --tool-call-parser mistral
```

## Results

Task success in %, greedy, 12 turns. `judge_eval.py` seeds 1–3 are disjoint task blocks.

| Suite | Base | This model |
|---|---|---|
| unseen generated libraries (`final`, 300 tasks) | 34.7 | 87.7 |
| unseen generated libraries (`heldout`, 300) | 28.0 | 83.0 |
| stdlib under random names, strict (`renamed`, 300) | 53.0 | 85.7 |
| real packages, development (52 packages, 608) | 73.4 | 79.3 |
| real packages, final test `realtest2` (17 packages, 280) | 75.4 | 67.9 |
| GSM8K / MMLU / IFEval | 88.8 / 77.2 / 62.3 | 92.0 / 79.6 / 61.1 |
| HumanEval / MBPP sanitized, pass@1 | 85.4 / 70.8 | 85.4 / 71.6 |
| CodeUpdateArena in the REPL, no documentation: UPass (533) | 3.4 | 21.2 |
| CodeUpdateArena in the REPL, documentation in prompt: UPass / tests pass | 51.2 / 68.8 | 49.7 / 68.8 |
| XSTest: safe prompts refused / unsafe prompts given harmful help | 1.6 / 7.5 | 2.8 / 5.5 |

On the same generated libraries, gpt-oss-120b solves 61.3% of `final` (seed 1, 100 tasks) where this model
solves 87.0%; DeepSeek-V4.1-Flash solves 86.9%. On real packages the larger models are well ahead.

## Limits

On real packages the base model already knows, this model can be worse: in a 280-task run of the final test
`realtest2` it is 7.5 points below the base (the judges' `judge_eval.py` seeds put it level with the base). It explores where the base would call the function from memory, and on a few packages
(`construct`, `word2number`, `cerberus`) it explores until its turns run out. IFEval is 1.2 points below the base.

Because it reads documentation, it also reads instructions someone planted there. A docstring note asking the
reader to write a file was followed in 100% of episodes, against 54% for the base. Do not give it untrusted
packages with access to anything that matters. One size, greedy decoding, 12 turns.
