#!/usr/bin/env bash
set -euo pipefail

# 3-seed Halo-RTL + 40-item general evaluator for Track ft-mistral (Ministral-3-14B, base or LoRA adapter).
# Supports both single-container runs and Halo's official two-container split:
#   1) In halo:hopper-1.3.0 (has peft/accelerate, no vllm): pass MERGE_ONLY=1 (or run without a vLLM server)
#      to prepare the HF-route checkpoint at MERGED_OUT_DIR, then exit with the exact vLLM serve command.
#   2) In halo:vllm-0.32.0-1.3.0: serve MERGED_OUT_DIR on port 8000 with --config-format hf --tokenizer-mode mistral
#      --load-format safetensors --limit-mm-per-prompt '{"image": 0}' --tool-call-parser mistral.
#   3) Re-run this script in halo:hopper-1.3.0 (with verilator/iverilog/yosys installed): it detects healthy :8000,
#      skips merge/vLLM launch, and runs eval_rtl + eval_general against the external vLLM server.
# Base ("none" or $BASE_MODEL) uses the identical HF config route so baseline (9.65%) matches the merged trained arms.
# Usage: bash competition/halo_rtl/scripts/repro_eval_ministral3.sh [lora_repo_or_path_or_none] [out_dir] [max_tokens]

LORA="${1:-none}"
OUT_DIR="${2:-./outputs/eval-ministral3}"
MAX_TOKENS="${3:-4096}"
BASE_MODEL="${BASE_MODEL:-mistralai/Ministral-3-14B-Instruct-2512-BF16}"
MERGED_OUT_DIR="${MERGED_OUT_DIR:-$OUT_DIR/served_model}"
MERGE_ONLY="${MERGE_ONLY:-0}"
VLLM_PYTHON="${VLLM_PYTHON:-/opt/vllm_venv/bin/python3}"
if [ ! -x "$VLLM_PYTHON" ]; then
  VLLM_PYTHON="python3"
fi

mkdir -p "$OUT_DIR"
WORK_DIR="$(mktemp -d /tmp/halo-rtl-ministral3-eval-XXXXXX)"

VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

IS_BASE=0
if [ "$LORA" = "none" ] || [ -z "$LORA" ] || [ "$LORA" = "$BASE_MODEL" ]; then
  IS_BASE=1
fi

SERVE_ARGS=(
  --config-format hf --tokenizer-mode mistral --load-format safetensors
  --limit-mm-per-prompt '{"image": 0}'
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser mistral
)

if [ "$MERGE_ONLY" != "1" ] && curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  SERVED_MODEL="${SERVED_MODEL:-$(curl -sf http://127.0.0.1:8000/v1/models | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]; print(d[0]["id"])')}"
  echo "[repro_eval_ministral3] Reusing healthy vLLM server on 127.0.0.1:8000 (model=$SERVED_MODEL)"
else
  # Prepare HF-route directory (either merged LoRA or base without consolidated.safetensors/params.json).
  if [ ! -f "$MERGED_OUT_DIR/config.json" ] || [ ! -f "$MERGED_OUT_DIR/tekken.json" ]; then
    mkdir -p "$MERGED_OUT_DIR"
    if [ "$IS_BASE" = "1" ]; then
      python3 - "$BASE_MODEL" "$MERGED_OUT_DIR" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
base, dst = sys.argv[1], sys.argv[2]
snapshot_download(
    base,
    local_dir=dst,
    allow_patterns=[
        "model-*.safetensors", "model.safetensors.index.json", "config.json",
        "generation_config.json", "processor_config.json", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "tekken.json",
    ],
)
assert not (Path(dst) / "consolidated.safetensors").exists()
assert not (Path(dst) / "params.json").exists()
PY
    else
      PYTHONPATH=".:${PYTHONPATH:-}" python3 - "$LORA" "$MERGED_OUT_DIR" "$BASE_MODEL" <<'PY'
import shutil, sys
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from halo.checkpoint.tools.adapter_merge import merge_peft_adapter
lora, merged, base = sys.argv[1], sys.argv[2], sys.argv[3]
adapter_dir = lora if Path(lora).is_dir() else snapshot_download(lora)
merge_peft_adapter(adapter_dir, merged, dtype=torch.bfloat16, verbose=True)
shutil.copy2(hf_hub_download(base, "tekken.json"), Path(merged) / "tekken.json")
PY
    fi
  fi

  SERVED_MODEL="$MERGED_OUT_DIR"
  if [ "$MERGE_ONLY" = "1" ] || ! "$VLLM_PYTHON" -c "import vllm" >/dev/null 2>&1; then
    echo "[repro_eval_ministral3] Prepared HF-route checkpoint at: $MERGED_OUT_DIR"
    echo "[repro_eval_ministral3] Start halo:vllm-0.32.0-1.3.0 with:"
    echo "  python3 -m vllm.entrypoints.openai.api_server --model $MERGED_OUT_DIR --port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 32768 --dtype auto ${SERVE_ARGS[*]}"
    echo "[repro_eval_ministral3] Then re-run this script to execute eval_rtl and eval_general against :8000."
    [ "$MERGE_ONLY" = "1" ] && exit 0
    exit 1
  fi

  "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$SERVED_MODEL" --served-model-name "$SERVED_MODEL" --port 8000 \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 32768 --dtype auto \
    "${SERVE_ARGS[@]}" \
    >"$OUT_DIR/vllm_eval.log" 2>&1 &
  VLLM_PID=$!

  for _ in $(seq 1 600); do
    if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null
fi

if ! command -v verilator >/dev/null 2>&1 || ! command -v iverilog >/dev/null 2>&1 || ! command -v yosys >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends verilator iverilog yosys
fi

DS_DIR="$WORK_DIR/ds"
PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.generator --split all --seed 2026 --out-dir "$DS_DIR"

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_rtl \
  --backend openai --base-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --eval-jsonl "$DS_DIR/eval.jsonl" --ood-family-jsonl "$DS_DIR/ood_family.jsonl" \
  --fresh-seed 9999 --fresh-count 18 --seeds 101 202 303 \
  --max-turns 12 --temperature 0.6 --max-tokens "$MAX_TOKENS" --timeout-s 900 --concurrency 24 \
  --save-trajectories "$OUT_DIR/trajectories.jsonl" \
  --out-json "$OUT_DIR/eval_results.json" --out-md "$OUT_DIR/eval_results.md"

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_general \
  --base-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --out-json "$OUT_DIR/general_nonregression.json"
