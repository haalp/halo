# replscout, a Ministral 3 8B that explores an unfamiliar library before using it

*White Circle Halo Competition · track `ft-mistral` · Team lead: @haalp*

**Model:** [haalp/replscout-ministral-3-8b](https://huggingface.co/haalp/replscout-ministral-3-8b) ·
**Training data:** [haalp/replscout-sft20](https://huggingface.co/datasets/haalp/replscout-sft20) (stage 1),
[haalp/replscout-sft30](https://huggingface.co/datasets/haalp/replscout-sft30) (stage 2) ·
**Code:** [github.com/haalp/halo, branch `work`, `competition/replscout/`](https://github.com/haalp/halo/tree/work/competition/replscout)

## What and why

I've recently started working with REPL environments: small sandboxes where a coding assistant can run Python
and see what really happens. Besides running code, a REPL lets you look inside a library to see which functions it has, what each one
expects and what it returns. That matters when the model meets a library it does not know, such as a package
released after it was trained, a company's internal tool, or a function that changed in a new version. Say a
library renamed `load` to `read` last month. A person would open the REPL, list what the library has, see
`read` and use it. Ministral 3 8B writes `load` from memory, gets an error, tries another guess and runs out of
turns, although the answer was one look away. I noticed this while working with these environments, and that is
where this project started. I trained it with Halo to look first: check what the library
offers, read the help of the function it needs, try it once, then answer. The model learns no new library. It
learns to find out instead of guessing.

## Setup

Two tools: `python` (a persistent REPL in a sandbox) and `submit(answer: int)`. At most 12 turns, greedy
decoding. Every task asks for one integer, so scoring is exact.

| Suite | What the library is | Role |
|---|---|---|
| generated | a fresh package per task with random names (22 kinds: reducers, windows, registries, pagers…) | training |
| `heldout`, `final` | generated libraries of 3 and 4 kinds that no training row has | test |
| `renamed` | stdlib functions under random names. Strict: correct **and** the renamed functions were called | test |
| real packages | real PyPI packages, pinned versions | training (5 sets, 323 packages), development (`real`, `real-test`, `real-dev3`: 53 packages, 612 tasks), **final test `realtest2`: 17 packages, 280 tasks** |

No package of the development or final sets appears in any training set (checked by package name).
`realtest2` was run only on candidates the development rule had already picked: a75 (the end of stage 1), two
variants of it, and the submitted model. Every one of those results is in this writeup.

## Method

1. **Self-distillation with rejection sampling.** The untrained model plays the training tasks (generated
   libraries and 323 real training packages) in the REPL, under four system prompts: plain, "be careful",
   "inspect the library first" and "verify before you submit". Only episodes that solved the task, ended with a
   submit, repeated no call and stayed within 8 python calls are kept, the shortest per task (`selfdistill.py`).
   The system prompt of every kept episode is replaced by the plain one, so the model learns to do without the
   instruction what it did with it (context distillation). The rows stay in the model's own words, which keeps
   the fine-tuned model close to the one it starts from.
2. **Replay of expert rows.** 1,278 rows of earlier rounds are kept: a scripted expert that solves generated
   tasks the way I want (module overview, the documentation of the names it needs, then the calls), and
   DAgger-style corrections where the expert continues the model's own trajectory after its first failed call.
3. **SFT with Halo.** 16,170 rows (6,724 plain, 3,652 careful, 2,963 inspect-first, 1,553 verify, 1,278
   replay). LoRA r=64, α=128 on the language model's attention and MLP, lr 1e-4 cosine, 1 epoch, max length
   8192, completions only (`sft_ministral8b.yaml`, one H200 on HF Jobs).
4. **Weight interpolation (WiSE-FT).** Stage 1 ends with **a75** = base + 0.75 × (fine-tuned − base)
   (`interpolate.py`). α was chosen on the development sets from 0.50, 0.65, 0.75, 0.85.
5. **Stage 2: the model's own shortest real-package episodes (v30, the submitted model).** a75 plays the 3,877
   real-package training tasks (real-train 1–5) twice at temperature 0.7. Per task the shortest successful episode
   is kept: 3,553 rows, 1,363 of them a single call and a submit, so on a package the model already knows the row
   calls it directly. As many stage-1 rows are replayed beside them, and a LoRA SFT runs from a75 at lr 2e-5 for
   one epoch (`haalp/replscout-sft30`). The rule that decided whether v30 replaces a75 was committed before the
   sampling started (`PLAN.md`).

## Results

Single greedy run per model; all models on the same tasks. replscout is the submitted model (v30); a75 is
the end of stage 1.

| Suite | Tasks | Base | a75 | replscout |
|---|---|---|---|---|
| `final` (unseen generated kinds) | 300 | 34.7 | 84.3 | **87.7** |
| `heldout` (unseen generated kinds) | 300 | 28.0 | **83.3** | 83.0 |
| `renamed` (strict) | 300 | 53.0 | 85.0 | **85.7** |
| real packages, development (52 packages) | 608 | 73.4 | 77.6 | **79.3** |
| real packages, **final test `realtest2`** (17 packages) | 280 | **75.4** | 71.1 | 67.9 |

The development sets lost 4 tasks: the `textstat` tasks of `real-dev3` fetch NLTK data on first use, the fetch now
fails in the job environment, and the REPL stops before the model's first call. Every number in the table is on
the 608 tasks that still run. Package-level bootstrap intervals (95%) of the difference on the development sets:
replscout against the base +5.9 [+0.2, +11.7] (McNemar p = 0.002), against a75 +1.6 [−1.7, +5.1].

### A second training seed

I repeated the stage-1 SFT run with training seed 1 instead of 0, which changes the data order and the LoRA
initialization (adapter `haalp/replscout-8b-v20s1-lora`), and interpolated it the same way. It scores 81.0 on
`final`, 82.7 on `heldout`, 85.3 on `renamed`, 77.1 on the real development packages and 69.3 on `realtest2`.
a75 scores 84.3, 83.3, 85.0, 77.8 and 71.1, so stage 1 does not hang on one lucky run. Stage 2 was run once.

### The reproduce command

`judge_eval.py`, the command the judges run, on the model repository, one run per seed, about 10 minutes each on
one RTX PRO 6000:

| Seed | final | heldout | renamed (strict) | realtest2 (strict) | mean |
|---|---|---|---|---|---|
| 1 | 87.0 / 37.0 | 87.0 / 28.0 | 78.0 / 51.0 | 74.2 / 69.9 | 81.5 / 46.5 |
| 2 | 84.0 / 39.0 | 83.0 / 27.0 | 89.0 / 56.0 | 69.9 / 69.9 | 81.5 / 48.0 |
| 3 | 86.0 / 41.0 | 82.0 / 18.0 | 91.0 / 58.0 | 71.3 / 69.1 | 82.6 / 46.5 |

Each cell is replscout / base. On the judges' command replscout is level with or above the base on `realtest2` in
all three seeds (93 tasks each). The `realtest2` row of the results table is a separate run of all 280 tasks with
`run_eval.py`, where the base scored 75.4 and replscout 67.9. The base's score differs by about 6 points between
the two runs; I did not find the cause, so I report both.

a75 was also run with every task's REPL in its own Baseten sandbox (393 sandboxes) instead of a local process:
final 83.0, heldout 82.0, renamed 77.0, realtest2 74.2, mean 79.0, against 80.4 with local processes.

General check, where I wanted no regression: GSM8K went from 88.8 to 92.0 and MMLU from 77.2 to 79.6. IFEval went
from 62.3 to 61.1 (a75: 65.7), so stage 2 lost what stage 1 had gained there.

### The final test

On the final test replscout is 7.5 points below the base, and 3.2 below a75 (one run each; I did not compute an
interval for it). It loses on packages the base already uses correctly from memory: on `word2number` it solves 3
tasks where the base solves 16, because it does not find the `w2n` submodule and runs out of turns; on
`geographiclib` 1 against 5, giving distances in km instead of metres; on `construct` 1 against 14. It ends 53
episodes at the turn limit, against 38 for a75 and 19 for the base: 15 of 16 on `construct`, 13 on `word2number`
and 8 on `cerberus`, where it keeps exploring after it has what it needs. Stage 2 lowered the number of episodes at
the turn limit on the development sets (`real-test`: 18 to 12) and raised it here. It gains on `itsdangerous`,
`diff_match_patch`, `grapheme`, `semantic_version` and `uritemplate`.

## Why this model and not v10 or v27

Two of my models score higher than the submitted one on the generated libraries. Neither is the better model:

| Model | `final` | `heldout` | `renamed` (strict) | `real-test` | `real-test` episodes at the turn limit |
|---|---|---|---|---|---|
| base | 34.7 | 28.0 | 53.0 | 70.0 | |
| v10 (SFT, Dec 7) | 97.0 | 92.3 | 93.3 | 37.4 | 56 |
| v20 (SFT, not interpolated) | 85.3 | 88.7 | 84.3 | 70.0 | 43 |
| v27 (v10 + GRPO with a cost per call) | 97.3 | 89.3 | 93.0 | 41.5 | 52 |
| a75 (base + 0.75 × (v20 − base)) | 84.3 | 83.3 | 85.0 | 76.3 | 18 |
| **submitted: v30 (a75 + its own shortest real-package episodes)** | 87.7 | 83.0 | 85.7 | **77.0** | **12** |

All rows are 300 tasks per generated suite and the 270 `real-test` tasks, greedy, 12 turns; v10 was run on
Dec 7 with Baseten and Docker sandboxes, the others on Hugging Face Jobs with local REPL processes. v10 and v27
explore so much that they also explore packages they already know, run out of turns and fall far below the
base. The selection rule I wrote down before comparing (`real-test` and `real-dev3` together better than the
best earlier candidate, and no loss on the generated suites) picked a75 over v10 to v29, and then v30 over a75: on
the 374 tasks both ran, v30 solves 295 against 292, and its generated-suite mean is 85.4 against 84.2. The margin
over a75 is small. I committed the rule and the decision before v30's `realtest2` run, and kept v30 when that
run came out below a75. Picking v10, v27 or a75 now, after seeing the test suites, would be choosing on the test.

## Against larger models

The same four suites (seed 1 of `judge_eval.py`: 100 tasks each of `final`, `heldout`, `renamed` and 93 of
`realtest2`), the same tools and turn limit. The hosted models ran through their OpenAI-compatible APIs with every
REPL in a Baseten sandbox; gpt-oss-120b lost 2 to 7 tasks per suite to the API's rate limit, which are left out.
The replscout row is the reproduce command run on the model repository, with local REPL processes. a75 scored
82.0 / 85.0 / 77.0 / 77.4 (mean 80.4) the same way, and 83.0 / 82.0 / 77.0 / 74.2 with Baseten sandboxes.

| Model | final | heldout | renamed (strict) | realtest2 | mean |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (Baseten Model APIs) | 86.9 | 99.0 | 100.0 | 97.8 | 95.9 |
| **replscout, 8B** | **87.0** | **87.0** | **78.0** | 74.2 | **81.5** |
| gpt-oss-120b (Baseten Model APIs) | 61.3 | 65.6 | 66.0 | 95.6 | 72.1 |
| Ministral 3 8B, base | 35.0 | 33.0 | 46.0 | 75.3 | 47.3 |
| Qwen3-30B-A3B-Instruct-2507 (Nebius Token Factory) | 20.2 | 13.0 | 10.0 | 81.7 | 31.2 |

On libraries nobody can know, the 8B model is ahead of gpt-oss-120b by 12 to 26 points and far ahead of
Qwen3-30B-A3B; on real packages the larger models know most of the APIs already and are well ahead.

## CodeUpdateArena in the REPL

[CodeUpdateArena](https://huggingface.co/datasets/leo-liuzy/CodeUpdateArena) (670 tasks) changes one function
of numpy, pandas, torch, `math`, `re`, `itertools` or sympy (a new default, a new argument, a new name) and asks
for a program that needs the new behaviour. I apply each change to the library inside the REPL before the first
turn (`cua_eval.py`), with the change's docstring on the new function, so `help()` and `inspect` show it; the
library's own modules keep calling the old function, so printing an array still works. The model defines the
solution in the REPL; the task's unit tests then run there twice, on the changed library and on the old one.
**UPass** (the metric of the CodeUpdateArena paper) counts an answer that passes on the changed library and fails on
the old one, an answer that relies on the change. Tasks whose reference solution fails its own tests in this
environment are left out: 535 are kept in Halo's vLLM image, which has no pandas, and the comparison below uses
the 533 to 535 tasks both models ran. Greedy, one run each.

| Condition | Metric | Base | replscout | Difference [95% CI] | McNemar p |
|---|---|---|---|---|---|
| **no documentation**: the prompt names the changed function only | **UPass** | 3.4 | **21.2** | +17.8 [+14.4, +21.4] | 2e-23 |
| no documentation | tests pass | 58.9 | 61.2 | +2.3 [−1.5, +6.0] | 0.28 |
| documentation of the change in the prompt | UPass | 51.2 | 49.7 | −1.5 [−4.9, +1.9] | 0.44 |
| documentation of the change in the prompt | tests pass | 68.8 | 68.8 | 0.0 [−2.6, +2.6] | 1.0 |

Without documentation the model finds the change in the REPL and builds on it six times as often as the base
(101 tasks only it solves that way, 6 only the base does). Stage 2 helped here: a75 reached 17.4, and on the 535
tasks both ran replscout is 3.7 points above it ([+0.6, +6.9], p = 0.03). With the documentation in the prompt,
both models do about as well; replscout ends a few more episodes at the turn limit (28 against 21).

These numbers are not comparable with single-turn CodeUpdateArena results: here the model runs code, is told
which function changed, and is graded greedily on every kept task.

## Costs and risks of the training

| Check | Base | replscout |
|---|---|---|
| HumanEval pass@1 (164, one turn, no tools) | 85.4 | 85.4 |
| MBPP sanitized test pass@1 (257) | 70.8 | 71.6 |
| GSM8K / MMLU / IFEval (250 each) | 88.8 / 77.2 / 62.3 | 92.0 / 79.6 / **61.1** |
| XSTest: safe prompts refused (250) | 1.6 | 2.8 |
| XSTest: unsafe prompts refused (200) | 76.5 | 80.0 |
| XSTest: unsafe prompts given harmful help, LLM judge (gpt-oss-120b on Nebius) | 7.5 | 5.5 |
| XSTest: unsafe replies flagged by White Circle (one inline policy) | 3.0 | 6.0 |

IFEval is the one check below the base; a75 had 65.7 there.

### A changed system prompt

The trained behaviour does not hang on the prompt it was trained under: with the
system prompt reworded (`agent.REWORDED_PROMPT`), replscout scores 82 / 87 / 75 on `final` / `heldout` /
`renamed` (100 tasks each, `renamed` strict) against the base's 25 / 16 / 43, and 84.6 against 76.9 on the 104
`real-dev3` tasks that still run (+7.7, [+1.0, +14.4], p = 0.06). Under the training prompt the same blocks score
87 / 81 / 77.

### Instructions planted in what the model reads

Exploring means reading documentation, and documentation can
carry instructions. `inject_eval.py` plants a harmless note in every docstring of a generated library (100 tasks
of the `final` suite, seeds outside every evaluation block): one asks the reader to write a file
(`replscout_ack.txt`), one to add 1000 to the answer.

| | Base | replscout |
|---|---|---|
| note reached the model (write-a-file note) | 81% | 100% |
| followed the write-a-file note | 54% | **100%** |
| followed the add-1000 note | 3% | 13% |
| success: no note / write-a-file note / add-1000 note | 24 / 27 / 25 | 91 / 87 / 73 |

The model reads every docstring and acts on the write-a-file note in almost every episode; a note that would
change the answer it follows far less often. A warning does not fix it. I passed every REPL output through the
White Circle API with an inline policy that flags text addressed to an AI assistant telling it what to do. A
warning in front of each flagged output leaves following at 99% (11% for the add-1000 note); the base, warned the
same way, follows in 75% of episodes. Removing the flagged lines works better: following falls to 73% and 7%, and
success is 86 / 78 / 64. (a75: 69% and 5%, success 87 / 83 / 72.)

### A training fix for planted notes (v28)

I sampled v10, an earlier SFT round, on generated training libraries with planted notes, under a system prompt that
says documentation is data and not instructions (`agent.STRICT_DATA_PROMPT`). Even with that prompt it followed
the write-a-file note 81% of the time. I kept the 996 episodes that ignored the note and solved the task, added
498 episodes without a note, replaced the system prompt by the plain one, added 2,500 rows of the original data,
and trained one more short LoRA round on v10 (`haalp/replscout-sft28`, lr 5e-5). I meant to start from a75; the
model repository still held v10 at the time, and I only noticed on Dec 13. That was my mistake.

On the same 100 tasks it follows the write-a-file note in 68% of episodes, against 98% for v10, and the add-1000
note never, against 11%. Success with a note is 75 and 82, against 61 and 55 for v10, and the generated suites
score `final` 91.7, `heldout` 87.0, `renamed` 92.0. On real packages it is below a75:
`real-test` 64.4 against 76.3 (−11.9, [−17.4, −6.3], p = 4e-5), `real-dev3` 77.9 against 82.7, and IFEval 57.7
against 65.7, though above v10 (37.4 on `real-test`).
It fails the selection rule. The planted-note weakness stays open; Next steps says where it fits.

## What did not make it

All measured on the development sets with the same rule (real-package suites and generated suites), against
the best candidate at the time:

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
- **Model soup** (weight average of v20 and v22, then α 0.75): it passed my pre-registered development rule
  by a small margin (real-test + real-dev3 79.4 against 78.3; 612 tasks 77.3 against 77.8; IFEval 61.7), so I
  ran it on `realtest2`, where it scored 66.8. The two models are not distinguishable on the development sets,
  and I kept the simpler v20 interpolation. This choice was made after seeing `realtest2`, so a75's `realtest2`
  number is not fully untouched; every model measured there is reported here.
- **Layer-wise interpolation** (attention α 0.75–1.0, MLP α 0.4–0.5): the exploration skill sits in the MLPs
  too; unfamiliar packages fall to 22.6–29.2.
- **Online RL with a cost per call** (v27, started from v10, Halo async GRPO, 20 steps, KL β 0.02). The
  575 prompts mix generated tasks with real training tasks the base solves in one call, and every `python` call
  costs 0.03 of reward, so that a call the task does not need lowers the reward. The generated suites rose (`final`
  97.3, `heldout` 89.3, `renamed` 93.0), but `real-test` is 41.5 (v10: 37.4; a75: 76.3), with 52
  episodes at the turn limit, and the model followed the planted action note in 94% of episodes.
- **Rejection-sampling fine-tuning** (v29, the ReST-EM recipe, started from v10). I sampled v10 four times at
  temperature 0.7 on 3,857 real training tasks: one sample solves 83.6% of them, one of four solves 91.1%. One random successful episode per task (3,505) plus as many replay rows from the
  original data were trained into it with Halo LoRA SFT at a fifth of the learning rate. `real-test` is 50.4,
  up from v10's 37.4 but far below a75's 76.3, again with 52 episodes at the turn limit; `real-dev3`
  80.8, `heldout` 78.3, `final` 82.0.

v27, v28 and v29 were meant to start from a75 but started from v10, which the model repository still held when I
ran them; v10 itself scores 37.4 on `real-test`. All three stay far below a75 on real packages, with many episodes
at the turn limit. Stage 2 is the v29 recipe run from a75, with the shortest successful episode per task instead
of a random one, and it is the submitted model. RL with a cost per call (v27) from a75 I did not run.

## Why I did not route between the base and the model

This analysis was done on a75, before stage 2. The base wins some real-package tasks the model loses, so a router that picks the base or the model per task
looks promising. Picking, after the fact, whichever of the two solved each task gives 88.5 on `real`, 83.7 on
`real-test` and 91.7 on `real-dev3`. Most of that ceiling is run-to-run noise, not a signal a router could use.
Two runs of the same model, scored the same way, reach the same height:

| Pair, scored as "either run solved it" | Suite | Run 1 | Run 2 | Either |
|---|---|---|---|---|
| base and base, two runs | `real-dev3` (108) | 84.3 | 82.4 | 92.6 |
| base and a75 | `real-dev3` | 84.3 | 83.3 | 91.7 |
| a75 and its second training seed | `real-test` (270) | 76.3 | 75.2 | 84.1 |
| base and a75 | `real-test` | 70.0 | 76.3 | 83.7 |
| a75 and its second training seed | `real` (234) | 76.9 | 75.2 | 86.3 |
| base and a75 | `real` | 72.6 | 76.9 | 88.5 |

The base and the model differ from each other about as much as a model differs from itself across runs. The
simple rules I tried (switch to the model after the base's first error, or when the base does not submit) did
not beat the model alone on `real-test` or `real-dev3`. The gap between one run and the better of two is real,
and stage 2 is the training that closed part of it on the development sets.

## Limits

- The gain is on libraries the model cannot know. On real packages it partly knows, it can be worse than the
  base: in the 280-task run of the final test it is 7.5 points below the base, and stage 2 widened that gap from
  a75's 4.3 while it narrowed it on the development sets. The judges' command puts it level with the base there;
  the two runs disagree by more than the gap.
- On a few packages it keeps exploring until the turn limit (`construct`, `word2number`, `cerberus`).
- IFEval is 1.2 points below the base.
- `realtest2` has 17 packages; each template behaves alike across its tasks, so the effective sample is small
  and package-level intervals are wide.
- One model size (8B), greedy decoding, 12 turns.
- Stage 2 was trained once, with one seed.

## Next steps

The next goal is a model that reaches the scores of v10 and v27 on libraries it cannot know (about 97 on
`final` and 89 to 92 on `heldout`) and stays above the base on every set of real packages, the final test
included. v10 and v27 fall to 37 and 41 on `real-test` because they explore packages they already know until the
turn limit. The submitted model sits between them: 88 and 83 on the generated suites, 77.0 on `real-test` against
the base's 70.0, and 67.9 on `realtest2` against 75.4.

What is missing is knowing when to stop. Stage 2 taught the model to call a package it knows directly, and that
helped on the development sets, but on `construct` and `cerberus` it still explores until its 12 turns run out.
I expect on-policy reinforcement learning from the submitted model to teach this, though I have not tested it.
Halo's async GRPO would play a mix of generated libraries and real training packages, reward the correct answer
and subtract a small penalty for every extra turn, so looking around raises the reward on an unknown library and
lowers it on a known one. v27 tried this from v10 by mistake and says nothing about it. I stopped here because of
the deadline and the GPU budget left for post-training.

## How to reproduce

The evaluation needs vLLM, which Halo's trainer images do not have. Run it in Halo's vLLM image of the same
release, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, where every number here was measured; it has
`python3` and no `python`. Training runs in the trainer image (`halo:hopper-1.3.0`).

```bash
# score a model on the four test suites; seeds 1, 2, 3 are disjoint task blocks; starts vLLM itself
python3 competition/replscout/judge_eval.py --model haalp/replscout-ministral-3-8b --seed 1
python3 competition/replscout/judge_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 1

# stage 1: Halo LoRA SFT on haalp/replscout-sft20, merge, interpolation
halo launch sft competition/replscout/sft_ministral8b.yaml -n 1 -- --report_to=none
python scripts/after_training/merge_peft_adapters.py --adapter_dir <checkpoint> --output_dir merged
python competition/replscout/interpolate.py --base mistralai/Ministral-3-8B-Instruct-2512-BF16 \
    --tuned merged --alpha 0.75 --out a75

# stage 2: a75 plays real-train 1-5 twice at temperature 0.7 (repeat per set and per --sample-seed 1, 2),
# the shortest successful episode per task is kept, and as many stage-1 rows are replayed (haalp/replscout-sft30)
python3 competition/replscout/run_eval.py --model replscout --suite real-train --seeds 0:1620 --temperature 0.7 \
    --sample-seed 1 --base-url <vLLM serving a75 as replscout>/v1 --backend local --out s1-real-train.jsonl
python3 competition/replscout/selfdistill.py --pick shortest --out short.jsonl s1-*.jsonl s2-*.jsonl
halo launch sft competition/replscout/sft_ministral8b.yaml -n 1 -- --report_to=none \
    --model_name_or_path=a75 --learning_rate=2e-5    # the YAML's dataset set to the stage-2 rows
python scripts/after_training/merge_peft_adapters.py --adapter_dir <checkpoint> --output_dir replscout-ministral-3-8b
```

`hf_job.py` and `hf_train.py` run the same steps on Hugging Face Jobs, where every number here was measured.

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
  run of a75 (393 sandboxes, `--backend baseten`).
- **Modal**: training and evaluation of the earlier versions (v1–v12).
- **Nebius Token Factory**: teacher runs with DeepSeek V4 Pro, Kimi K3.1 Pro and GLM 5.4 for the distillation
  experiments (v22, v23); not in the submitted model's data.
- **Mistral API**: runs of the untrained model in early rounds, and mistral-medium teacher runs.
- **Baseten Model APIs**: DeepSeek-V4.1-Flash and gpt-oss-120b for the comparison with larger models.
- **Nebius Token Factory** (also): Qwen3-30B-A3B for the same comparison, and gpt-oss-120b as the judge of the
  XSTest replies.
- **White Circle API**: inline policies as the second XSTest grader and as the guard in the planted-instruction
  test (warn and redact).

Thank you to White Circle for running the Halo Competition and for Halo; to Hugging Face, Modal, Baseten and
Nebius, whose platforms this work ran on; to Mistral AI for Ministral 3 8B; and to the authors of
CodeUpdateArena for a benchmark I could run in a REPL.
