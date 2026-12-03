#!/usr/bin/env bash
set -euo pipefail

# Self-contained single-GPU 3-seed Halo-RTL + 40-item general evaluator for Ministral-3-14B (base or LoRA adapter).
# vLLM serves no runtime LoRA on the mistral3 composite, so an adapter is merged into the BF16 base first.
# Usage: bash competition/halo_rtl/scripts/repro_eval_ministral3.sh [lora_repo_or_path_or_none] [out_dir] [max_tokens]

LORA="${1:-none}"
OUT_DIR="${2:-./outputs/eval-ministral3}"
MAX_TOKENS="${3:-4096}"
BASE_MODEL="${BASE_MODEL:-mistralai/Ministral-3-14B-Instruct-2512-BF16}"
VLLM_PYTHON="${VLLM_PYTHON:-/opt/vllm_venv/bin/python3}"
if [ ! -x "$VLLM_PYTHON" ]; then
  VLLM_PYTHON="python3"
fi

if ! command -v verilator >/dev/null 2>&1 || ! command -v iverilog >/dev/null 2>&1 || ! command -v yosys >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends verilator iverilog yosys
fi

mkdir -p "$OUT_DIR"
WORK_DIR="$(mktemp -d /tmp/halo-rtl-ministral3-eval-XXXXXX)"
DS_DIR="$WORK_DIR/ds"
PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.generator --split all --seed 2026 --out-dir "$DS_DIR"

VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$WORK_DIR"
}
trap cleanup EXIT

if [ "$LORA" = "none" ]; then
  SERVED_MODEL="$BASE_MODEL"
  SERVE_ARGS=(--config-format mistral --tokenizer-mode mistral --load-format mistral)
else
  MERGED="$WORK_DIR/merged"
  PYTHONPATH=".:${PYTHONPATH:-}" python3 - "$LORA" "$MERGED" "$BASE_MODEL" <<'PY'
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
  SERVED_MODEL="$MERGED"
  SERVE_ARGS=(--config-format hf --tokenizer-mode mistral --load-format safetensors --limit-mm-per-prompt '{"image": 0}')
fi

"$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$SERVED_MODEL" --served-model-name "$SERVED_MODEL" --port 8000 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 32768 --dtype auto \
  "${SERVE_ARGS[@]}" \
  --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser mistral \
  >"$OUT_DIR/vllm_eval.log" 2>&1 &
VLLM_PID=$!

for _ in $(seq 1 600); do
  if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null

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
