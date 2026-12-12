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

Made for the **White Circle Halo Competition** (track `ft-mistral`). Post-trained with
[Halo](https://github.com/whitecircle/halo) to explore an unfamiliar Python library in a REPL before using it.

Ministral 3 8B Instruct, LoRA SFT on 16,170 REPL episodes (`haalp/replscout-sft20`), merged, then interpolated
with the base: weights = base + 0.75 × (fine-tuned − base). Code, recipe and evaluation: `competition/replscout/`
in the team's public fork of Halo.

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
| unseen generated libraries (`final`, 300 tasks) | 34.7 | 84.3 |
| unseen generated libraries (`heldout`, 300) | 28.0 | 83.3 |
| stdlib under random names, strict (`renamed`, 300) | 53.0 | 85.0 |
| real packages, development (53 packages, 612) | 73.2 | 77.8 |
| real packages, final test `realtest2` (17 packages, 280) | 75.4 | 71.1 |
| GSM8K / MMLU / IFEval | 88.8 / 77.2 / 62.3 | 91.2 / 79.6 / 65.7 |

## Limits

On real packages the base model already knows, this model can be worse: it explores where the base would call
the function from memory (on `realtest2`: `word2number`, `geographiclib`, `construct`). The difference on
`realtest2` is not significant (package bootstrap 95% interval −18.4 to +7.5 points). One size, greedy decoding,
12 turns.
