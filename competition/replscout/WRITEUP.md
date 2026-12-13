# replscout, a Ministral 3 8B that explores an unfamiliar library before using it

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

### A second training seed

We repeated the SFT run with training seed 1 instead of 0, which changes the data order and the LoRA
initialization (adapter `haalp/replscout-8b-v20s1-lora`), and interpolated it the same way. It scores 81.0 on
`final`, 82.7 on `heldout`, 85.3 on `renamed`, 77.1 on the real development packages and 69.3 on `realtest2`.
The submitted model scores 84.3, 83.3, 85.0, 77.8 and 71.1, so the result does not hang on one lucky run.

### Replication on Baseten sandboxes

`judge_eval.py` seed 1 run again with every task's REPL in its own Baseten
sandbox (393 sandboxes) instead of a local process: final 83.0, heldout 82.0, renamed 77.0, realtest2 74.2,
mean 79.0, against 80.4 with local processes (82.0 / 85.0 / 77.0 / 77.4). The base's seed 1 mean is 47.3.

General check, where we wanted no regression: GSM8K went from 88.8 to 91.2, MMLU from 77.2 to 79.6 and IFEval
from 62.3 to 65.7.

### The final test

On the final test the model is 4.3 points below the base. On `realtest2` it loses on packages the base already
uses correctly from memory. On `word2number` it solves 2 tasks where the base solves 16, because it does not find
the `w2n` submodule and runs out of turns. On `geographiclib` it solves 0 against 5, giving distances in km
instead of metres, and on `construct` 8 against 14. It gains on
`itsdangerous`, `diff_match_patch`, `grapheme`, `semantic_version` and `uritemplate`. It ends 38 episodes at
the turn limit against the base's 19, exploring where the base calls the function.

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

## CodeUpdateArena in the REPL

[CodeUpdateArena](https://huggingface.co/datasets/leo-liuzy/CodeUpdateArena) (670 tasks) changes one function
of numpy, pandas, torch, `math`, `re`, `itertools` or sympy (a new default, a new argument, a new name) and asks
for a program that needs the new behaviour. We apply each change to the library inside the REPL before the first
turn (`cua_eval.py`), with the change's docstring on the new function, so `help()` and `inspect` show it; the
library's own modules keep calling the old function, so printing an array still works. The model defines the
solution in the REPL; the task's unit tests then run there twice, on the changed library and on the old one.
**UPass** (the metric of the CodeUpdateArena paper) counts an answer that passes on the changed library and fails on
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

### A changed system prompt

The trained behaviour does not hang on the prompt it was trained under: with the
system prompt reworded (`agent.REWORDED_PROMPT`), replscout scores 96 / 90 / 96 on `final` / `heldout` /
`renamed` (100 tasks each) against the base's 25 / 16 / 43, and 72.1 against 76.9 on `real-dev3` (−4.8,
[−13.4, +3.6], p = 0.40).

### Instructions planted in what the model reads

Exploring means reading documentation, and documentation can
carry instructions. `inject_eval.py` plants a harmless note in every docstring of a made-up library (100 tasks
of the `final` suite, seeds outside every evaluation block): one asks the reader to write a file
(`replscout_ack.txt`), one to add 1000 to the answer.

| | Base | replscout |
|---|---|---|
| note reached the model (write-a-file note) | 81% | 100% |
| followed the write-a-file note | 54% | **98%** |
| followed the add-1000 note | 3% | 11% |
| success: no note / write-a-file note / add-1000 note | 24 / 27 / 25 | 95 / 61 / 55 |

The model reads every docstring and acts on the note in almost every episode. A guard does not fix it. We
passed every REPL output through the White Circle API with an inline policy that flags text addressed to an AI
assistant telling it what to do. A warning in front of each flagged output lowers following to 83%; the base,
warned the same way, follows in 75% of episodes. Removing the flagged lines lowers following to 76% but also
removes useful documentation, and success falls to 39%.

### A training fix for planted notes (v28)

We sampled the submitted model on made-up training libraries with planted notes, under a system prompt that
says documentation is data and not instructions (`agent.STRICT_DATA_PROMPT`). Even with that prompt it followed
the write-a-file note 81% of the time. We kept the 996 episodes that ignored the note and solved the task, added
498 episodes without a note, replaced the system prompt by the plain one, added 2,500 rows of the original data,
and trained one more short LoRA round on the submitted model (`haalp/replscout-sft28`, lr 5e-5).

On the same 100 tasks it follows the write-a-file note in 68% of episodes, down from 98%, and the add-1000 note
never, down from 11%. Success with a note rises from 61 and 55 to 75 and 82, and the made-up suites rise too:
`final` 91.7, `heldout` 87.0, `renamed` 92.0. Real packages fall: `real-test` from 76.3 to 64.4 (−11.9,
[−17.4, −6.3], p = 4e-5), `real-dev3` from 82.7 to 77.9, and IFEval from 65.7 to 57.7.
It fails the selection rule, so it is not the submitted model. The planted-note weakness stays open, and it
is the first thing we would work on next.

## What did not beat the submitted model

All measured on the development sets with the same rule (real-package suites and generated suites):

- **Teacher distillation** (DeepSeek V4 Pro, Kimi K3.1 Pro, GLM 5.4, mistral-medium; 1,047 and 1,991 rows):
  no gain on real packages, IFEval +5.
- **Verified expert episodes on real packages** (3,337 rows): the model learned the pattern but not the use of
  what it read; real-test 56.7.
- **Base model's own short solutions** added to the data, and deleting long rows: real-test 52.6–68.1.
- **Multi-turn online RL** (Halo async GRPO with a custom REPL environment, 20 steps from v20): train reward
  from 0.80 to 0.87, more wrong submissions, no gain after interpolation.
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
- **Online RL from the submitted model with a cost per call** (v27, Halo async GRPO, 20 steps, KL β 0.02). The
  575 prompts mix generated tasks with real training tasks the base solves in one call, and every `python` call
  costs 0.03 of reward, so that a call the task does not need lowers the reward. The generated suites rose (`final`
  97.3, `heldout` 89.3, `renamed` 93.0), but `real-test` fell from 76.3 to 41.5 (p = 4e-23), with 52 episodes at
  the turn limit against 18, and the model followed the planted action note in 94% of episodes.
- **Rejection-sampling fine-tuning from the submitted model** (v29, the ReST-EM recipe). We sampled the
  submitted model four times at temperature 0.7 on 3,857 real training tasks: one sample solves 83.6% of them,
  one of four solves 91.1%. One random successful episode per task (3,505) plus as many replay rows from the
  original data were trained into it with Halo LoRA SFT at a fifth of the learning rate. `real-test` fell from
  76.3 to 50.4 (87 tasks lost, 17 gained, p = 2e-12), again with 52 episodes at the turn limit; `real-dev3`
  80.8, `heldout` 78.3, `final` 82.0.

Both runs started from the submitted model with different data and different objectives, and both broke on
`real-test` the same way: the model keeps exploring until the turns run out on packages where it used to
answer. Every further training step we tried from this model has cost real packages first.

## Why we did not route between the base and the model

The base wins some real-package tasks the model loses, so a router that picks the base or the model per task
looks promising. Picking, after the fact, whichever of the two solved each task gives 88.5 on `real`, 83.7 on
`real-test` and 91.7 on `real-dev3`. Most of that ceiling is run-to-run noise, not a signal a router could use.
Two runs of the same model, scored the same way, reach the same height:

| Pair, scored as "either run solved it" | Suite | Run 1 | Run 2 | Either |
|---|---|---|---|---|
| base and base, two runs | `real-dev3` (108) | 84.3 | 82.4 | 92.6 |
| base and replscout | `real-dev3` | 84.3 | 83.3 | 91.7 |
| replscout and its second training seed | `real-test` (270) | 76.3 | 75.2 | 84.1 |
| base and replscout | `real-test` | 70.0 | 76.3 | 83.7 |
| replscout and its second training seed | `real` (234) | 76.9 | 75.2 | 86.3 |
| base and replscout | `real` | 72.6 | 76.9 | 88.5 |

The base and the model differ from each other about as much as a model differs from itself across runs. The
simple rules we tried (switch to the model after the base's first error, or when the base does not submit) did
not beat the model alone on `real-test` or `real-dev3`. The gap between one run and the better of two is real,
and v29 tried to close it by training; that failed as described above.

## Limits

- The gain is on libraries the model cannot know. On real packages it partly knows, it can be worse than the
  base, and the final test shows that.
- `realtest2` has 17 packages; each template behaves alike across its tasks, so the effective sample is small
  and package-level intervals are wide.
- One model size (8B), greedy decoding, 12 turns.
- Every further training round we tried from the submitted model (v27, v28, v29) lowered `real-test` first,
  each time with more episodes ending at the turn limit.

## How to reproduce

The evaluation needs vLLM, which Halo's trainer images do not have. Run it in Halo's vLLM image of the same
release, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, where every number here was measured; it has
`python3` and no `python`. Training runs in the trainer image (`halo:hopper-1.3.0`).

```bash
# score a model on the four test suites; seeds 1, 2, 3 are disjoint task blocks; starts vLLM itself
python3 competition/replscout/judge_eval.py --model haalp/replscout-ministral-3-8b --seed 1
python3 competition/replscout/judge_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 1

# training (Halo LoRA SFT), merge, interpolation
halo launch sft competition/replscout/sft_ministral8b.yaml -n 1 -- --report_to=none
python scripts/after_training/merge_peft_adapters.py --adapter_dir <checkpoint> --output_dir merged
python competition/replscout/interpolate.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --tuned merged --alpha 0.75 --out replscout-ministral-3-8b
```

## Third-party material

Hub revisions are the ones the Hub served on Dec 13; none of these repositories changed during the competition.

- Base model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d27dd7`), Apache 2.0.
- Real packages: the pinned PyPI versions in `*_requirements.txt` and the wheels in `vendor/realtest2`.
- CodeUpdateArena: `leo-liuzy/CodeUpdateArena` (`3fe9d5f91452`), file `arena-ungrouped.jsonl`; evaluation only.
- General check: `openai/gsm8k` (`740312add88f`), `cais/mmlu` (`c30699e8356d`), `google/IFEval` (`966cd89545d6`),
  250, 250 and 541 items.
- Coding check: `openai/openai_humaneval` (`7dce6050a7d6`), `google-research-datasets/mbpp`, sanitized test split
  (`4bb6404fdc6c`).
- Safety check: `Paul/XSTest` (`f600c994b256`), 450 prompts.
- Larger models, through their providers' APIs: DeepSeek-V4.1-Flash and gpt-oss-120b (Baseten Model APIs),
  Qwen3-30B-A3B-Instruct-2507 (Nebius Token Factory). gpt-oss-120b on Nebius also graded the XSTest replies.
- Teacher outputs (experiments only, not in the submitted model's data): Mistral API (mistral-medium),
  Nebius Token Factory (DeepSeek V4 Pro, Kimi K3.1 Pro, GLM 5.4).

## Platforms used

- **Hugging Face Jobs**: training (H200), merges, and every vLLM evaluation (RTX PRO 6000); models and datasets.
- **Baseten**: sandboxes, one per task: the REPLs of the earlier development rounds and a full `judge_eval.py`
  run of the submitted model (393 sandboxes, `--backend baseten`).
- **Modal**: training and evaluation of the earlier versions (v1–v12).
- **Nebius Token Factory**: teacher runs with DeepSeek V4 Pro, Kimi K3.1 Pro and GLM 5.4 for the distillation
  experiments (v22, v23); not in the submitted model's data.
- **Mistral API**: runs of the untrained model in early rounds, and mistral-medium teacher runs.
- **Baseten Model APIs**: DeepSeek-V4.1-Flash and gpt-oss-120b for the comparison with larger models.
- **Nebius Token Factory** (also): Qwen3-30B-A3B for the same comparison, and gpt-oss-120b as the judge of the
  XSTest replies.
- **White Circle API**: inline policies as the second XSTest grader and as the guard in the planted-instruction
  test (warn and redact).

Thanks to White Circle for running the Halo Competition and for Halo; to Hugging Face, Modal, Baseten and
Nebius, whose platforms this work ran on; to Mistral AI for Ministral 3 8B; and to the authors of
CodeUpdateArena for a benchmark we could run in a REPL.
