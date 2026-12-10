#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PYTHON="${PYTHON:-python}"
MODEL="Qwen/Qwen3-4B-Instruct-2507"
MAX_LEN="${MAX_LEN:-4096}"
LIMIT="${LIMIT_PER_SPLIT:-0}"
LAYER="${HIDDEN_STATE_INDEX:-21}"
RUN_NAME="qwen3-4b-viprobe"
if [[ "${INCLUDE_PAPER_DATA:-0}" == "1" ]]; then
  RUN_NAME="qwen3-4b-viprobe-paper"
fi
RUN_ROOT="${RUN_ROOT:-probe/runs/$RUN_NAME/limit-${LIMIT}-maxlen-${MAX_LEN}}"
DATA_DIR="$RUN_ROOT/data"
OUTPUT_DIR="$RUN_ROOT/final_probe"
WANDB_ARGS=()
PAPER_ARGS=()

if [[ "${WANDB_ENABLED:-0}" == "1" ]]; then
  WANDB_ARGS=(--wandb --wandb-project "${WANDB_PROJECT:-answerability-probing-viprobe}"
              --wandb-artifact-name "$RUN_NAME-answerability-probe")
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

if [[ "${INCLUDE_PAPER_DATA:-0}" == "1" ]]; then
  if [[ -n "${TYDI_CACHE:-}" && -n "${UDHR_CACHE:-}" ]]; then
    PAPER_ARGS=(--tydi-cache "$TYDI_CACHE" --udhr-cache "$UDHR_CACHE")
  elif [[ -n "${TYDI_CACHE:-}${UDHR_CACHE:-}" ]]; then
    echo "Set both TYDI_CACHE and UDHR_CACHE, or leave both unset." >&2
    exit 1
  else
    TYDI_LIMIT="${TYDI_LIMIT:-3000}"
    UDHR_LIMIT="${UDHR_LIMIT:-0}"
    PAPER_ROOT="$RUN_ROOT/paper-acts-layer-${LAYER}-tydi-${TYDI_LIMIT}-udhr-${UDHR_LIMIT}"
    "$PYTHON" data/fetch_sources.py --only tydiqa mist-sample mist-test
    "$PYTHON" data/extract_qa_templates.py
    "$PYTHON" data/tydi/build_tydiqa.py
    "$PYTHON" data/udhr/build_rows.py
    for source in tydi udhr; do
      per_language="$TYDI_LIMIT"
      if [[ "$source" == udhr ]]; then
        per_language="$UDHR_LIMIT"
      fi
      PYTHONPATH="$PWD/probe/probing${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON" -u probe/probing/extract_activations.py \
        --source "$source" --split train --limit-per-lang "$per_language" \
        --model "$MODEL" --prompt-style bare --pooling last --max-len 1024 \
        --save-layers "$LAYER" --token-budget "${TOKEN_BUDGET:-8192}" \
        --require-gpu --out "$PAPER_ROOT/$source"
    done
    PAPER_ARGS=(--tydi-cache "$PAPER_ROOT/tydi" --udhr-cache "$PAPER_ROOT/udhr")
  fi
fi

mkdir -p "$OUTPUT_DIR"
cp "$DATA_DIR/manifest.json" "$OUTPUT_DIR/data_manifest.json"
"$PYTHON" -u probe/viquad2/train_probe.py \
  --train-cache "$train_cache" --validation-cache "$validation_cache" \
  --fixed-hidden-state-index "$LAYER" --l2-values "${L2:-0.001}" \
  --min-answerable-accuracy "${MIN_ANSWERABLE_ACCURACY:-0.90}" \
  --out "$OUTPUT_DIR" "${PAPER_ARGS[@]}" "${WANDB_ARGS[@]}"

echo "Probe artifact: $OUTPUT_DIR"
