# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: nebius, modal, baseten, white-circle
- Team lead: @haalp
- Branch of the public fork that holds the final code: work

## What changed and why

Ministral 3 8B, given a Python REPL and a task on a library it does not know, guesses the API and retries the
guess. I post-trained it with Halo (LoRA SFT, `competition/replscout/sft_ministral8b.yaml`) on 14,892 of its own
solved REPL episodes, collected under four system prompts (plain, careful, inspect-first, verify) and stored with
the plain prompt, plus 1,278 replayed expert rows (16,170 rows). The fine-tuned weights are interpolated with the base
(alpha 0.75, `interpolate.py`) to keep what the base knows; that is a75. In stage 2, a75 played the real-package
training tasks, and its shortest successful episode per task, with as many stage-1 rows, trained it once more with
Halo (`haalp/replscout-sft30`), so that it calls a package it already knows directly. The model learns to look at a
library before using it.

## Result

Task success in %, greedy, 12 turns, one RTX 6000 PRO, vLLM 0.32. `judge_eval.py` seeds 1-3 are disjoint task
blocks, one run each, base and model in the same image; mean of the four suites: base 47.0, ours 81.9.

| Suite | Base (seeds 1/2/3) | Ours (seeds 1/2/3) |
|---|---|---|
| final (unseen generated kinds) | 37.0 / 39.0 / 41.0 | 87.0 / 84.0 / 86.0 |
| heldout (unseen generated kinds) | 28.0 / 27.0 / 18.0 | 87.0 / 83.0 / 82.0 |
| renamed stdlib, strict | 51.0 / 56.0 / 58.0 | 78.0 / 89.0 / 91.0 |
| realtest2 (17 real packages), strict | 69.9 / 69.9 / 69.1 | 74.2 / 69.9 / 71.3 |

Real packages, development (608 tasks): 73.4 -> 79.3. A separate 280-task run of realtest2: 75.4 -> 67.9. GSM8K 88.8 -> 92.0, MMLU 77.2 -> 79.6, IFEval 62.3 -> 61.1, HumanEval 85.4 -> 85.4, MBPP 70.8 -> 71.6.

CodeUpdateArena run in the REPL (533 tasks, a library function changed inside the REPL): with no documentation
in the prompt, answers that rely on the change (UPass) rise from 3.4 to 21.2; with the documentation in the
prompt, both models do about as well (UPass 51.2 and 49.7, tests passed 68.8 and 68.8).

## How to reproduce

```bash
python3 competition/replscout/judge_eval.py --model haalp/replscout-ministral-3-8b --seed 1
```

Run it in Halo's vLLM image of the same release, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (the
trainer images have no vLLM), on one GPU with 24 GB or more (measured on RTX 6000 PRO). Run it with
`--model mistralai/Ministral-3-8B-Instruct-2512-BF16` for the base.

## What it builds on

WiSE-FT weight interpolation (Wortsman et al. 2022), context distillation (Snell et al. 2022), DAgger (Ross et
al. 2011). CodeUpdateArena (tasks, tests and UPass) for evaluation only. No code or data of other participants.

## Limits

On real packages the base already knows, the model can be worse: on a 280-task run of realtest2 it scores 67.9
against 75.4, while the judge_eval seeds put it level with the base. It explores where the base would call the
function from memory, on a few packages until the turn limit. IFEval 61.1 against 62.3. It follows instructions
planted in documentation far more often than the base (100% against 54% for a write-a-file note).
One model size, greedy decoding, 12 turns.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @haalp, 2026-12-02
