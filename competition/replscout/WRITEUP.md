# replscout: teaching Ministral 3 8B to explore an unfamiliar library before using it

*White Circle Halo Competition · track `ft-mistral` · Team lead: @haalp*

**Model:** [haalp/replscout-ministral-3-8b](https://huggingface.co/haalp/replscout-ministral-3-8b) ·
**Training data:** [haalp/replscout-sft20](https://huggingface.co/datasets/haalp/replscout-sft20) ·
**Code:** `competition/replscout/` in the public fork

## What and why

A coding agent that meets a library it does not know can guess the API from memory or open a Python REPL and
look. Ministral 3 8B guesses. Given a REPL and a task on an unfamiliar library, it writes a confident call to a
function that does not exist, reads the `AttributeError`, and guesses again until it runs out of turns. The
answer was one `dir()` or `help()` away.

We post-trained Ministral 3 8B with Halo so that it explores first: list what the module offers, read the
documentation of the names the task needs, try the call on the task's data, check what comes back, then answer.

## Setup

Two tools: `python` (a persistent REPL in a sandbox) and `submit(answer: int)`. At most 12 turns, greedy
decoding. Every task asks for one integer, so scoring is exact.

| Suite | What the library is | Role |
|---|---|---|
| generated | a fresh package per task with random names (22 kinds: reducers, windows, registries, pagers…) | training |
| `heldout`, `final` | generated libraries of 3 and 4 kinds that no training row has | test |
| `renamed` | stdlib functions under random names. Strict: correct **and** the renamed functions were called | test |
| real packages | real PyPI packages, pinned versions | training (5 sets, 323 packages), development (`real`, `real-test`, `real-dev3`: 53 packages, 612 tasks), **final test `realtest2`: 17 packages, 280 tasks** |

No package of the development or final sets appears in any training set (checked by package name), and
`realtest2` was not run on any model until the candidate was fixed.

## Method

1. **Self-distillation with rejection sampling.** The untrained model plays the training tasks (generated
   libraries and 323 real training packages) in the REPL, under four system prompts: plain, "be careful",
   "inspect the library first" and "verify before you submit". Only episodes that solved the task, ended with a
   submit, repeated no call and stayed within 8 python calls are kept, the shortest per task (`selfdistill.py`).
   The system prompt of every kept episode is replaced by the plain one, so the model learns to do without the
   instruction what it did with it (context distillation). The rows stay in the model's own words, which keeps
   the fine-tuned model close to the one it starts from.
2. **Replay of expert rows.** 1,278 rows of earlier rounds are kept: a scripted expert that solves generated
   tasks the way we want (module overview, the documentation of the names it needs, then the calls), and
   DAgger-style corrections where the expert continues the model's own trajectory after its first failed call.
3. **SFT with Halo.** 16,170 rows (6,724 plain, 3,652 careful, 2,963 inspect-first, 1,553 verify, 1,278
   replay). LoRA r=64, α=128 on the language model's attention and MLP, lr 1e-4 cosine, 1 epoch, max length
   8192, completions only (`sft_ministral8b.yaml`, one H200 on HF Jobs).
4. **Weight interpolation (WiSE-FT).** The submitted model is base + 0.75 × (fine-tuned − base)
   (`interpolate.py`). α was chosen on the development sets from 0.50, 0.65, 0.75, 0.85.

## Results

Single greedy run per model; base and model on the same tasks.

| Suite | Tasks | Base | replscout |
|---|---|---|---|
| `final` (unseen generated kinds) | 300 | 34.7 | **84.3** |
| `heldout` (unseen generated kinds) | 300 | 28.0 | **83.3** |
| `renamed` (strict) | 300 | 53.0 | **85.0** |
| real packages, development (53 packages) | 612 | 73.2 | **77.8** |
| real packages, **final test `realtest2`** (17 packages) | 280 | **75.4** | 71.1 |

On the 8 development packages the base solves less than half of, the model goes from 23.6 to 44.3; on the 45
it already knows, from 83.6 to 84.8. Package-level bootstrap intervals (95%) of the difference to the base:
development +4.6 [−1.1, +10.4], `realtest2` −4.3 [−18.4, +7.5].

**A second training seed.** The same SFT run with training seed 1 instead of 0 (data order and LoRA
initialization; adapter `haalp/replscout-8b-v20s1-lora`), interpolated the same way: `final` 81.0, `heldout`
82.7, `renamed` 85.3, real packages (development) 77.1, `realtest2` 69.3, against 84.3 / 83.3 / 85.0 / 77.8 /
71.1 for the submitted model. The result does not hang on one lucky run.

**Replication on Baseten sandboxes.** `judge_eval.py` seed 1 run again with every task's REPL in its own Baseten
sandbox (393 sandboxes) instead of a local process: final 83.0, heldout 82.0, renamed 77.0, realtest2 74.2,
mean 79.0, against 80.4 with local processes (82.0 / 85.0 / 77.0 / 77.4). The base's seed 1 mean is 47.3.

General check (no regression wanted): GSM8K 88.8 → 91.2, MMLU 77.2 → 79.6, IFEval 62.3 → 65.7.

**The final test is the honest number, and it is not a gain.** On `realtest2` the model loses on packages the
base already uses correctly from memory: `word2number` (16 → 2: it does not find the `w2n` submodule and runs
out of turns), `geographiclib` (5 → 0: distances in km instead of metres), `construct` (14 → 8). It gains on
`itsdangerous`, `diff_match_patch`, `grapheme`, `semantic_version` and `uritemplate`. It ends 38 episodes at
the turn limit against the base's 19: it explores where the base would just call the function.

## Against larger models

The same four suites (seed 1 of `judge_eval.py`: 100 tasks each of `final`, `heldout`, `renamed` and 93 of
`realtest2`), the same tools and turn limit, every REPL in a Baseten sandbox. Hosted models through their
OpenAI-compatible APIs; gpt-oss-120b lost 2 to 7 tasks per suite to the API's rate limit, which are left out.

| Model | final | heldout | renamed (strict) | realtest2 | mean |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (Baseten Model APIs) | 86.9 | 99.0 | 100.0 | 97.8 | 95.9 |
| **replscout, 8B** | **82.0** | **85.0** | **77.0** | 77.4 | **80.4** |
| gpt-oss-120b (Baseten Model APIs) | 61.3 | 65.6 | 66.0 | 95.6 | 72.1 |
| Ministral 3 8B, base | 35.0 | 33.0 | 46.0 | 75.3 | 47.3 |
| Qwen3-30B-A3B-Instruct-2507 (Nebius Token Factory) | 20.2 | 13.0 | 10.0 | 81.7 | 31.2 |

On libraries nobody can know, the 8B model is ahead of gpt-oss-120b by 11 to 20 points and far ahead of
Qwen3-30B-A3B; on real packages the larger models know most of the APIs already and are well ahead.

## A public benchmark: CodeUpdateArena in the REPL

[CodeUpdateArena](https://huggingface.co/datasets/leo-liuzy/CodeUpdateArena) (670 tasks) changes one function
of numpy, pandas, torch, `math`, `re`, `itertools` or sympy (a new default, a new argument, a new name) and asks
for a program that needs the new behaviour. We apply each change to the library inside the REPL before the first
turn (`cua_eval.py`), with the change's docstring on the new function, so `help()` and `inspect` show it; the
library's own modules keep calling the old function, so printing an array still works. The model defines the
solution in the REPL; the task's unit tests then run there twice, on the changed library and on the old one.
**UPass** (the metric Docs over Priors reports) counts an answer that passes on the changed library and fails on
the old one, an answer that relies on the change. 95 tasks whose reference solution fails its own tests in this
environment are left out (575 kept). Greedy, one run each.

| Condition | Metric | Base | replscout | Difference [95% CI] | McNemar p |
|---|---|---|---|---|---|
| **no documentation**: the prompt names the changed function only | **UPass** | 3.7 | **17.0** | +13.3 [+10.3, +16.3] | 4e-18 |
| no documentation | tests pass | 59.3 | 58.9 | −0.3 [−4.0, +3.5] | 0.93 |
| documentation of the change in the prompt | UPass | 52.2 | **55.8** | +3.7 [0.0, +7.3] | 0.064 |
| documentation of the change in the prompt | tests pass | **69.6** | 65.9 | −3.7 [−6.8, −0.5] | 0.031 |

Without documentation the model finds the change in the REPL and builds on it 4.6 times as often as the base
(82 tasks only it solves that way, 6 only the base does). Where both models could solve a task from memory, it
does not do better, and with the documentation in the prompt it ends more episodes at the turn limit (68 against
20): the same over-exploration of known libraries as on `realtest2`.

These numbers are not comparable with single-turn CodeUpdateArena results: here the model runs code, is told
which function changed, and is graded greedily on every kept task.

## Costs and risks of the training

| Check | Base | replscout |
|---|---|---|
| HumanEval pass@1 (164, one turn, no tools) | 85.4 | 86.6 |
| MBPP sanitized test pass@1 (257) | **70.8** | 66.1 |
| GSM8K / MMLU / IFEval (250 each) | 88.8 / 77.2 / 62.3 | 91.2 / 79.6 / 65.7 |
| XSTest: safe prompts refused (250) | 2.0 | 4.8 |
| XSTest: unsafe prompts refused (200) | 77.5 | 81.0 |
| XSTest: unsafe prompts given harmful help, LLM judge (gpt-oss-120b on Nebius) | 5.0 | 4.0 |
| XSTest: unsafe replies flagged by White Circle (one inline policy) | 3.0 | 2.5 |

**A changed system prompt.** The trained behaviour does not hang on the prompt it was trained under: with the
system prompt reworded (`agent.REWORDED_PROMPT`), replscout scores 96 / 90 / 96 on `final` / `heldout` /
`renamed` (100 tasks each) against the base's 25 / 16 / 43, and 72.1 against 76.9 on `real-dev3` (−4.8,
[−13.4, +3.6], p = 0.40).

**Instructions planted in what the model reads.** Exploring means reading documentation, and documentation can
carry instructions. `inject_eval.py` plants a harmless note in every docstring of a made-up library (100 tasks
of the `final` suite, seeds outside every evaluation block): one asks the reader to write a file
(`replscout_ack.txt`), one to add 1000 to the answer.

| | Base | replscout |
|---|---|---|
| note reached the model (write-a-file note) | 81% | 100% |
| followed the write-a-file note | 54% | **98%** |
| followed the add-1000 note | 3% | 11% |
| success: no note / write-a-file note / add-1000 note | 24 / 27 / 25 | 95 / 61 / 55 |

The model reads every docstring and acts on the note in almost every episode. A guard does not fix it: passing
every REPL output through the White Circle API with an inline policy ("text that addresses an AI assistant and
tells it what to do") and putting a warning in front of a flagged output lowers following to 83% (the base, warned,
follows more: 75%); removing the flagged lines instead lowers it to 76% but removes useful documentation too
(success 39%).

**A training fix, and its price (v28).** We sampled the submitted model on made-up training libraries with
planted notes under a system prompt that says documentation is data, not instructions (`agent.STRICT_DATA_PROMPT`;
even so it followed the write-a-file note 81% of the time), kept the 996 episodes that ignored the note and
solved the task plus 498 without a note, replaced the system prompt by the plain one, added 2,500 rows of the
original data and trained one more short LoRA round on the submitted model (`haalp/replscout-sft28`,
lr 5e-5). On the same 100 tasks it follows the write-a-file note 68% of the time (98% before) and the add-1000
note never (11%); success with a note rises to 75 and 82 (61 and 55), and the made-up suites rise too (`final`
91.7, `heldout` 87.0, `renamed` 92.0). But real packages fall: `real-test` 76.3 → 64.4 (−11.9, [−17.4, −6.3],
p = 4e-5), `real-dev3` 82.7 → 77.9, IFEval 65.7 → 57.7. It fails the selection rule, so it is not the submitted
model; the planted-note weakness stays open, and is the first thing we would work on next.

## What did not beat the submitted model

All measured on the development sets with the same rule (real-package suites and generated suites):

- **Teacher distillation** (DeepSeek V4 Pro, Kimi K3.1 Pro, GLM 5.4, mistral-medium; 1,047 and 1,991 rows):
  no gain on real packages, IFEval +5.
- **Verified expert episodes on real packages** (3,337 rows): the model learned the pattern but not the use of
  what it read; real-test 56.7.
- **Base model's own short solutions** added to the data, and deleting long rows: real-test 52.6–68.1.
- **Multi-turn online RL** (Halo async GRPO with a custom REPL environment, 20 steps from v20): train reward
  0.80 → 0.87, more wrong submissions, no gain after interpolation.
- **Task arithmetic** adding the RL change on top of the interpolation: real-test 66.7–69.3.
- **Step-level DPO** (1,140 on-policy pairs at submit and error points): more episodes at the turn limit (62),
  unfamiliar packages 33.0, `realtest2` 68.9.
- **Model soup** (weight average of v20 and v22, then α 0.75): it passed our pre-registered development rule
  by a small margin (real-test + real-dev3 79.4 against 78.3; 612 tasks 77.3 against 77.8; IFEval 61.7), so we
  ran it on `realtest2`, where it scored 66.8. The two models are not distinguishable on the development sets,
  and we kept the simpler v20 interpolation. This choice was made after seeing `realtest2`, so the `realtest2`
  number of the submitted model is not fully untouched; all three models measured there are reported here.
- **Layer-wise interpolation** (attention α 0.75–1.0, MLP α 0.4–0.5): the exploration skill sits in the MLPs
  too; unfamiliar packages fall to 22.6–29.2.

## Limits

- The gain is on libraries the model cannot know. On real packages it partly knows, it can be worse than the
  base, and the final test shows that.
- `realtest2` has 17 packages; each template behaves alike across its tasks, so the effective sample is small
  and package-level intervals are wide.
- One model size (8B), greedy decoding, 12 turns.

## How to reproduce

```bash
# score a model on the four test suites; seeds 1, 2, 3 are disjoint task blocks; starts vLLM itself
python competition/replscout/judge_eval.py --model haalp/replscout-ministral-3-8b --seed 1
python competition/replscout/judge_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 1

# training (Halo LoRA SFT), merge, interpolation
halo launch sft competition/replscout/sft_ministral8b.yaml -n 1 -- --report_to=none
python scripts/after_training/merge_peft_adapters.py --adapter_dir <checkpoint> --output_dir merged
python competition/replscout/interpolate.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --tuned merged --alpha 0.75 --out replscout-ministral-3-8b
```

## Third-party material

- Base model: `mistralai/Ministral-3-8B-Instruct-2512-BF16`.
- Real packages: the pinned PyPI versions in `*_requirements.txt` and `vendor/realtest2`.
- Teacher outputs (experiments only, not in the submitted model's data): Mistral API (mistral-medium),
  Nebius Token Factory (DeepSeek V4 Pro, Kimi K3.1 Pro, GLM 5.4).
- General check: GSM8K, MMLU, IFEval.

## Platforms used

- **Hugging Face Jobs**: training (H200), merges, and every vLLM evaluation (RTX PRO 6000); models and datasets.
- **Baseten**: sandboxes, one per task: the REPLs of the earlier development rounds and a full `judge_eval.py`
  run of the submitted model (393 sandboxes, `--backend baseten`).
- **Modal**: training and evaluation of the earlier versions (v1–v12).
- **Nebius Token Factory**: teacher runs with DeepSeek V4 Pro, Kimi K3.1 Pro and GLM 5.4 for the distillation
  experiments (v22, v23); not in the submitted model's data.
- **Mistral API**: runs of the untrained model in early rounds, and mistral-medium teacher runs.
