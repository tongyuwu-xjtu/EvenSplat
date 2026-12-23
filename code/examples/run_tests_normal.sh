#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || -z "$1" || -z "$2" ]]; then
    echo "Usage: $0 SCENE_DIR NEW_RESULT_DIR" >&2
    exit 2
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ ! -d "$1/images" || ! -d "$1/sparse" || ! -s "$1/GT.txt" || ! -s "$1/MIXED.txt" ]]; then
    echo "Expected images/, sparse/, GT.txt and MIXED.txt in $1" >&2
    exit 2
fi
if [[ -e "$2" || -L "$2" ]]; then
    echo "Choose a new output directory. Path already exists: $2" >&2
    exit 2
fi
python "$ROOT/examples/simple_trainer_ours.py" default \
    --data-dir "$1" \
    --result-dir "$2" \
    --data-factor 4 \
    --test-every 8 \
    --max-steps 10000 \
    --eval-steps 10000 \
    --save-steps 10000 \
    --ply-steps 10000 \
    --strategy.refine-stop-iter 7000 \
    --strategy.no-absgrad \
    --save-ply
