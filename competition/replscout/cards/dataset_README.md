---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo
  - tool-use
  - code
---

# replscout-sft20

Made for the **White Circle Halo Competition** (track `ft-mistral`). Writeup and explainer:
[huggingface.co/spaces/haalp/replscout](https://huggingface.co/spaces/haalp/replscout). The stage-1 training set of
[haalp/replscout-ministral-3-8b](https://huggingface.co/haalp/replscout-ministral-3-8b); stage 2 is
[haalp/replscout-sft30](https://huggingface.co/datasets/haalp/replscout-sft30).

16,170 chat rows with tool calls (`messages`, `tools`), one per solved REPL episode. Tools: `python` (a
persistent REPL) and `submit(answer: int)`.

| `suite` | Rows | What it is |
|---|---|---|
| `self-bare` | 6,724 | Ministral 3 8B's own solved episodes, plain system prompt |
| `self-careful` | 3,652 | its solved episodes under a "be careful" prompt, stored with the plain prompt |
| `self-hint` | 2,963 | under an "inspect the library first" prompt, stored with the plain prompt |
| `self-verify` | 1,553 | under a "verify before you submit" prompt, stored with the plain prompt |
| `replay` | 1,278 | earlier rounds: a scripted expert on generated libraries, and expert continuations of the model's own trajectories after its first failed call |

Episodes were kept only if they solved the task, ended with a submit, repeated no call and used at most 8 python
calls; the shortest per task (`competition/replscout/selfdistill.py`). The libraries are generated packages with
random names and 323 real PyPI packages; none of the evaluation packages appear here.

Generated with `mistralai/Ministral-3-8B-Instruct-2512-BF16` (vLLM on Hugging Face Jobs, and the Mistral API).
