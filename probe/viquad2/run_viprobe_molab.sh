#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
MAX_LEN="${MAX_LEN:-4096}"
LIMIT="${LIMIT_PER_SPLIT:-0}"
RUN_ROOT="${RUN_ROOT:-probe/runs/qwen3-4b-viprobe/limit-${LIMIT}-maxlen-${MAX_LEN}}"
DATA_DIR="$RUN_ROOT/data"
OUTPUT_DIR="$RUN_ROOT/final_probe"
WANDB_ARGS=()

if [[ "${WANDB_ENABLED:-0}" == "1" ]]; then
  WANDB_ARGS=(--wandb --wandb-project "${WANDB_PROJECT:-answerability-probing-viprobe}"
              --wandb-artifact-name "qwen3-4b-viprobe-answerability-probe")
  if [[ -n "${WANDB_RUN_NAME:-}" ]]; then
    WANDB_ARGS+=(--wandb-run-name "$WANDB_RUN_NAME")
  fi
fi

"$PYTHON" -u probe/viquad2/prepare_viprobe.py \
  --output-dir "$DATA_DIR" --limit-per-split "$LIMIT"

for split in train validation; do
  input="$DATA_DIR/$split.jsonl"
  digest="$(sha256sum "$input" | cut -c1-16)"
  cache="$RUN_ROOT/activations/$split-$digest"
  "$PYTHON" -u probe/viquad2/extract_activations.py \
    --input "$input" --out "$cache" --model "$MODEL" --max-len "$MAX_LEN" \
    --token-budget "${TOKEN_BUDGET:-8192}" --require-gpu
  "$PYTHON" - "$cache/meta.jsonl" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    rows = [json.loads(line) for line in file if line.strip()]
truncated = sum(row["context_truncated"] for row in rows)
print(f"Truncated contexts: {truncated}/{len(rows)}", flush=True)
if truncated:
    raise SystemExit("Raise MAX_LEN and rerun so context_sufficient labels remain valid.")
PY
  if [[ "$split" == train ]]; then
    train_cache="$cache"
  else
    validation_cache="$cache"
  fi
done

mkdir -p "$OUTPUT_DIR"
cp "$DATA_DIR/manifest.json" "$OUTPUT_DIR/data_manifest.json"
"$PYTHON" -u probe/viquad2/train_probe.py \
  --train-cache "$train_cache" --validation-cache "$validation_cache" \
  --fixed-hidden-state-index "${HIDDEN_STATE_INDEX:-21}" --l2-values "${L2:-0.001}" \
  --min-answerable-accuracy "${MIN_ANSWERABLE_ACCURACY:-0.90}" \
  --out "$OUTPUT_DIR" "${WANDB_ARGS[@]}"

echo "Probe artifact: $OUTPUT_DIR"
