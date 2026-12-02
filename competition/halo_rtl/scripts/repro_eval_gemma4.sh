#!/usr/bin/env bash
set -euo pipefail

# Self-contained single-GPU 3-seed Halo-RTL + 40-item general evaluator for Gemma 4 26B-A4B (base or LoRA adapter).
# Usage: bash competition/halo_rtl/scripts/repro_eval_gemma4.sh [lora_repo_or_path_or_none] [out_dir] [reasoning_effort] [max_tokens]

LORA_PATH="${1:-none}"
OUT_DIR="${2:-./outputs/eval-gemma4}"
REASONING_EFFORT="${3:-medium}"
MAX_TOKENS="${4:-16384}"
BASE_MODEL="${BASE_MODEL:-google/gemma-4-26B-A4B-it}"
VLLM_PYTHON="${VLLM_PYTHON:-/opt/vllm_venv/bin/python3}"
if [ ! -x "$VLLM_PYTHON" ]; then
  VLLM_PYTHON="python3"
fi

if ! command -v verilator >/dev/null 2>&1 || ! command -v iverilog >/dev/null 2>&1 || ! command -v yosys >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends verilator iverilog yosys
fi

mkdir -p "$OUT_DIR"
DS_DIR="$(mktemp -d /tmp/halo-rtl-gemma4-eval-XXXXXX)"
PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.generator --split all --seed 2026 --out-dir "$DS_DIR"

VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$DS_DIR"
}
trap cleanup EXIT

LORA_ARGS=()
SERVED_MODEL="$BASE_MODEL"
if [ "$LORA_PATH" != "none" ] && [ -n "$LORA_PATH" ]; then
  LORA_ARGS+=(--enable-lora --max-lora-rank 64 --lora-modules "lora_adapter=$LORA_PATH")
  SERVED_MODEL="lora_adapter"
fi

"$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$BASE_MODEL" --served-model-name "$BASE_MODEL" --port 8000 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 65536 --dtype auto \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser gemma4 --reasoning-parser gemma4 \
  "${LORA_ARGS[@]}" \
  >"$OUT_DIR/vllm_eval.log" 2>&1 &
VLLM_PID=$!

for _ in $(seq 1 180); do
  if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then
    break
  fi
  sleep 2
done
curl -sf http://127.0.0.1:8000/health >/dev/null

EXTRA_BODY_ARGS=()
if [ -n "$REASONING_EFFORT" ] && [ "$REASONING_EFFORT" != "none" ]; then
  EXTRA_BODY_ARGS+=(--extra-body "{\"chat_template_kwargs\": {\"reasoning_effort\": \"$REASONING_EFFORT\"}}")
fi

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_rtl \
  --backend openai --base-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --eval-jsonl "$DS_DIR/eval.jsonl" --ood-family-jsonl "$DS_DIR/ood_family.jsonl" \
  --fresh-seed 9999 --fresh-count 18 --seeds 101 202 303 \
  --max-turns 12 --temperature 0.6 --max-tokens "$MAX_TOKENS" --timeout-s 900 --concurrency 32 \
  --save-trajectories "$OUT_DIR/trajectories.jsonl" \
  --out-json "$OUT_DIR/eval_results.json" --out-md "$OUT_DIR/eval_results.md" \
  "${EXTRA_BODY_ARGS[@]}"

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_general \
  --base-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --out-json "$OUT_DIR/general_nonregression.json" \
  "${EXTRA_BODY_ARGS[@]}"
