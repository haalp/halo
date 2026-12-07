# replscout: teaching Ministral 3 8B to look before it calls

*White Circle Halo Competition · track `ft-mistral` · Team lead: @haalp*

**Model:** [percivalry/replscout-ministral-3-8b](https://huggingface.co/percivalry/replscout-ministral-3-8b) ·
**Data:** [percivalry/replscout-sft](https://huggingface.co/datasets/percivalry/replscout-sft) ·
**Code:** `competition/replscout/` in the public fork

## What and why

A coding agent that meets a library it does not know has two options: guess the API from memory, or open a
Python REPL and look. Small models guess. Ministral 3 8B, given a REPL and a task on an unfamiliar library,
writes a confident call to a function that does not exist, reads the `AttributeError`, and guesses again until
it runs out of turns. Told to inspect first, it does better; handed the API reference, much better. The
knowledge is reachable from the REPL in every case, and the model does not reach for it.

We post-trained Ministral 3 8B with Halo (LoRA SFT) to explore an unfamiliar library in a persistent REPL
before using it: list what the module offers, read the documentation of the names the task needs, try the
call on the task's own data, look at what comes back, then answer. And, when a remembered name turns out not to
exist, to look at what does exist instead of guessing again.

## Setup

The model gets two tools: `python` (a persistent REPL) and `submit(answer: int)`, at most 12 turns, greedy
decoding. Every task asks for one integer, so success is exact. The REPL runs in an isolated sandbox: a Docker
container without network, or a **Baseten sandbox** (one per task, deleted at the end).

Task families:

| Suite | What the library is | Used for |
|---|---|---|
| generated (22 kinds) | a fresh Python package per task with random names: reducers, windows, sessions, units, registries, grids, builders, pagers… with distractors, submodules, missing docstrings, removed functions | training |
| `heldout`, `final` | generated libraries of 3 and 4 kinds that **no training row has** | test |
| `renamed` | real stdlib functions under random names, real docstrings. Strict metric: correct **and** the renamed functions were called | test (training uses other modules) |
| real packages | real PyPI packages under their own names, pinned versions | training (2 sets, 63 packages, for the submitted model), development (17), **final test (16, never trained on)** |

## Method

1. **Expert trajectories in a real REPL.** A scripted expert solves each generated task the way we want the
   model to: an overview of the module (names, signatures, first paragraph of each docstring), the full
   documentation of the names the task needs, a plan that maps each part of the task to a documented element,
   then the calls. Every step is executed in the sandbox; the expert's answer must equal the ground truth.
2. **Training on what the model actually does wrong (two DAgger-style rounds on real packages).** We ran the
   untrained model on tasks over 38 real packages, kept its own trajectory up to its first failed call, and let
   the expert continue from there: list what really exists, read the docs of what the task needs, try the call
   on the task's data, answer. Trajectories it solved without an error were kept as they were, so that a
   library the model already knows is still used directly. A second round ran the round-one model on 25 new
   packages and corrected the place where it now failed: after a second error, it restarted the whole search
   instead of continuing from what it had read.
3. **SFT with Halo** on Modal H100: LoRA r=64, α=128 on the language model, lr 1e-4 cosine, 2 epochs, max length
   6144, completions only (tool outputs are not trained on), 8,042 rows. Merged with Halo's merge tool and
   served with vLLM 0.32 on Modal L40S.

## Results

*FINAL TABLE: filled from `report.py` after the final run (three disjoint seed ranges per suite, mean [min–max]).*

<!-- RESULTS -->

Development numbers (single seed range, 234–300 tasks each), for the record of what we tried:

| Model | real packages (dev, 17) | heldout | renamed (strict) | final |
|---|---|---|---|---|
| base, bare | 75% | 26% | 56% | 40% |
| base, "inspect first" hint | 78% | 65% | 82% | 64% |
| base, API reference in the prompt | – | 81% | 97% | 86% |
| v7: generated libraries only | 43%* | 80% | 90% | 97% |
| v8: + real packages, expert-only | 44%* | 90% | 90% | 98% |
| v9: + round-1 corrections | 58% | 90% | 93% | 98% |
| **v10: + round-2 corrections (submitted)** | **69%** | **92%** | **93%** | **97%** |
| v11: rebalanced toward real rows | 59% | – | – | – |
| v12: v10 + round-3 corrections | 59% | 97%† | – | – |

\* partial runs (35 and 158 tasks). † 292 of 300 tasks.

## What did not work

- **Injected mistakes with scripted recoveries** (v3–v5a): the model learned to loop, on unseen kinds the number
  of episodes ending at the turn limit went from 2 to 20.
- **Making the expert read real packages from top to bottom** (v8): long documentation drowned the model; on
  packages it partly knew it did worse than without training.
- **Training on the model's own successes and on a third correction round** (v11, v12): better on generated
  libraries, 10 points worse on the real-package development set.
- **Templated reasoning leaks.** The trained model copies the expert's comments ("that is the shape expected")
  even when the printed output shows otherwise. On real packages this is the main failure we see.

## Limits

- On real packages the model partly knows, the trained model is **behind the untrained one** on our
  development set (69% vs 75–78%). The gains are on libraries it cannot know.
- The development set of real packages has 34 task templates; one template behaves the same on all of its
  tasks, so package-level swings between models are large.
- The Baseten sandboxes we used have outbound network; the Docker sandbox has none and is the strict option.
- Single model size (8B) for the submission; a 3B was used only as a test bench.

## How to reproduce

```bash
# score a model (base or ours) on the generated-library suites, seeds 1..3; starts vLLM itself
python competition/replscout/judge_eval.py --model percivalry/replscout-ministral-3-8b --seed 1

# the full report table, including real packages (needs Docker or BASETEN_API_KEY and a served model)
bash competition/replscout/eval_final.sh <base-url> replscout runs/v10 docker
python competition/replscout/report.py base=runs/base v10=runs/v10

# data and training
python competition/replscout/build_dataset.py --suite broad=400000:404400 --suite renamed-train=300000:300900 \
    --suite known=200000:200600 --backend docker --out train.jsonl
modal run competition/replscout/modal_app.py::train --size 8b --run v10 --epochs 2 --max-length 6144
```

## Platforms used

- **Modal**: all training (H100, Halo SFT), adapter merges, and every vLLM server for evaluation (L40S).
  *Spend: to fill from the Modal dashboard.*
- **Baseten**: sandboxes for the REPL, one per task, created and deleted by `sandbox.py`'s `baseten` backend;
  the real-package test set of the final evaluation ran there. *Sandboxes created and cost: to fill.*
- **Mistral API** (not a partner track): the untrained model's runs that the correction rounds were built from,
  and development baselines.
- **Hugging Face**: model and datasets.

## Third-party materials

Ministral 3 8B (Apache-2.0). The pinned PyPI packages in `*_requirements.txt`. Python stdlib documentation.
Related work: NovelAPIBench, SE-Bench, ExploraCoder, AppWorld, debug-gym, DAgger (Ross et al., 2011).
