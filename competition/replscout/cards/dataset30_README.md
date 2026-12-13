---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo
  - tool-use
  - code
---

# replscout-sft30

Made for the **White Circle Halo Competition** (track `ft-mistral`). Writeup and explainer:
[huggingface.co/spaces/haalp/replscout](https://huggingface.co/spaces/haalp/replscout). The stage-2 training set
of [haalp/replscout-ministral-3-8b](https://huggingface.co/haalp/replscout-ministral-3-8b); stage 1 is
[haalp/replscout-sft20](https://huggingface.co/datasets/haalp/replscout-sft20).

7,106 chat rows with tool calls (`messages`, `tools`), in the format of `replscout-sft20`, shuffled:

- 3,553 rows from the stage-1 model (a75) on the real-package training tasks (real-train 1–5). a75 played each
  task twice at temperature 0.7, and the shortest successful episode per task is kept, so on a package the model
  already knows the row calls it directly: 1,363 rows are one python call and a submit.
- 3,553 rows drawn at random from `replscout-sft20` (seed 30), so the habit of exploring an unknown library stays.

The file does not mark which half a row comes from.

Episodes were kept only if they solved the task, ended with a submit, repeated no call and used at most 8 python
calls (`competition/replscout/selfdistill.py --pick shortest`). None of the evaluation packages appear here.

Generated with a75 = `mistralai/Ministral-3-8B-Instruct-2512-BF16` + 0.75 × (stage-1 SFT − base), served by vLLM
on Hugging Face Jobs.
