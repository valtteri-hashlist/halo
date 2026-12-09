#!/usr/bin/env bash
set -euo pipefail

# Single-GPU 3-seed Halo-RTL + 40-item general evaluator for Qwen3-8B (base or LoRA adapter).
# Reuses an already-running vLLM container on 127.0.0.1:8000 if healthy.
# Usage: bash competition/halo_rtl/scripts/repro_eval_qwen3.sh [lora_repo_or_path_or_none] [out_dir] [enable_thinking] [max_tokens]

LORA_PATH="${1:-none}"
OUT_DIR="${2:-./outputs/eval-qwen3}"
ENABLE_THINKING="${3:-false}"
MAX_TOKENS="${4:-4096}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}"
VLLM_PYTHON="${VLLM_PYTHON:-/opt/vllm_venv/bin/python3}"
if [ ! -x "$VLLM_PYTHON" ]; then
  VLLM_PYTHON="python3"
fi

if ! command -v verilator >/dev/null 2>&1 || ! command -v iverilog >/dev/null 2>&1 || ! command -v yosys >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends verilator iverilog yosys
fi

mkdir -p "$OUT_DIR"
DS_DIR="$(mktemp -d /tmp/halo-rtl-qwen3-eval-XXXXXX)"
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
if [ "$LORA_PATH" != "none" ] && [ -n "$LORA_PATH" ] && [ "$LORA_PATH" != "$BASE_MODEL" ]; then
  LORA_ARGS+=(--enable-lora --max-lora-rank 64 --lora-modules "lora_adapter=$LORA_PATH")
  SERVED_MODEL="lora_adapter"
fi

if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "[repro_eval_qwen3] Reusing healthy vLLM server already listening on 127.0.0.1:8000 (model=$SERVED_MODEL)"
else
  if ! "$VLLM_PYTHON" -c "import vllm" >/dev/null 2>&1; then
    echo "[repro_eval_qwen3] ERROR: no vLLM server on 127.0.0.1:8000 and vllm is not installed in this container." >&2
    echo "[repro_eval_qwen3] Start halo:vllm-0.32.0-1.3.0 serving $BASE_MODEL ${LORA_ARGS[*]} on port 8000 first." >&2
    exit 1
  fi
  "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$BASE_MODEL" --served-model-name "$BASE_MODEL" --port 8000 \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 24576 --dtype auto \
    --chat-template jinja-templates/qwen3/qwen3-reasoning-effort.jinja \
    --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --enable-auto-tool-choice \
    --tool-call-parser hermes --reasoning-parser qwen3 \
    "${LORA_ARGS[@]}" \
    >"$OUT_DIR/vllm_eval.log" 2>&1 &
  VLLM_PID=$!

  for _ in $(seq 1 300); do
    if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null
fi

EXTRA_BODY="{\"chat_template_kwargs\": {\"enable_thinking\": ${ENABLE_THINKING}}}"

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_rtl \
  --backend openai --base-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --eval-jsonl "$DS_DIR/eval.jsonl" --ood-family-jsonl "$DS_DIR/ood_family.jsonl" \
  --fresh-seed 9999 --fresh-count 18 --seeds 101 202 303 \
  --max-turns 12 --temperature 0.6 --max-tokens "$MAX_TOKENS" --timeout-s 900 --concurrency 24 \
  --save-trajectories "$OUT_DIR/trajectories.jsonl" \
  --out-json "$OUT_DIR/eval_results.json" --out-md "$OUT_DIR/eval_results.md" \
  --extra-body "$EXTRA_BODY"

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_general \
  --base-url http://127.0.0.1:8000/v1 --model "$SERVED_MODEL" \
  --out-json "$OUT_DIR/general_nonregression.json" \
  --extra-body "$EXTRA_BODY"
