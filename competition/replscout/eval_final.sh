#!/bin/bash
# The report's evaluation, in one command, against an OpenAI-compatible endpoint that serves the model.
#
#   ./eval_final.sh <base-url> <model-name> <out-dir> [backend] [api-key-env]
#
# backend: docker (default; needs the images of Dockerfile.real built as below) or baseten (BASETEN_API_KEY).
# The endpoint: modal run --detach modal_app.py::serve --model <merged dir or Hub id>, which prints the URL; or
#   vllm serve <model> --enable-auto-tool-choice --tool-call-parser mistral --max-model-len 12288
#
# Suites, each in three disjoint seed ranges so that the spread can be reported:
#   real-test  real PyPI packages in no training set (realtest.py)          condition bare
#   final      generated libraries of four kinds in no training row         condition bare
#   heldout    generated libraries of three kinds in no training row        condition bare
#   renamed    stdlib functions under random names (strict: must call them) condition bare
# Then: python report.py <out-dir> ... prints the table.
set -euo pipefail
URL=$1; MODEL=$2; OUT=$3; BACKEND=${4:-docker}; KEY=${5:-VLLM_API_KEY}
cd "$(dirname "$0")"
mkdir -p "$OUT"
run() {  # suite start end
  "${PYTHON:-python3}" run_eval.py --model "$MODEL" --condition "${CONDITION:-bare}" --suite "$1" --seeds "$2:$3" --base-url "$URL" \
    --api-key-env "$KEY" --backend "$BACKEND" --concurrency "${CONCURRENCY:-8}" \
    --out "$OUT/$1-$2.jsonl" > "$OUT/$1-$2.log" 2>&1
}
for range in "9000 9090" "9090 9180" "9180 9270"; do run real-test $range & done; wait
for range in "7000 7100" "7100 7200" "7200 7300"; do run final $range & done; wait
for range in "3100 3200" "3200 3300" "3300 3400"; do run heldout $range & done; wait
for range in "4100 4200" "4200 4300" "4300 4400"; do run renamed $range & done; wait
echo "done: $OUT"
