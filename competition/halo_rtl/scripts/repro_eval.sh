#!/usr/bin/env bash
set -euo pipefail

# Single-GPU 3-seed Halo-RTL + 40-item general evaluator for Track ft-gpt-oss.
# Reuses an already-running vLLM container on 127.0.0.1:8000 if healthy.
# Usage: bash competition/halo_rtl/scripts/repro_eval.sh <model_id_or_path> [out_dir]

MODEL="${1:?Usage: bash competition/halo_rtl/scripts/repro_eval.sh <model_id_or_path> [out_dir]}"
OUT_DIR="${2:-./outputs/eval-rtl}"
VLLM_PYTHON="${VLLM_PYTHON:-/opt/vllm_venv/bin/python3}"
if [ ! -x "$VLLM_PYTHON" ]; then
  VLLM_PYTHON="python3"
fi

if ! command -v verilator >/dev/null 2>&1 || ! command -v iverilog >/dev/null 2>&1 || ! command -v yosys >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends verilator iverilog yosys
fi

mkdir -p "$OUT_DIR"
DS_DIR="$(mktemp -d /tmp/halo-rtl-eval-XXXXXX)"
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

if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "[repro_eval] Reusing healthy vLLM server already listening on 127.0.0.1:8000"
else
  if ! "$VLLM_PYTHON" -c "import vllm" >/dev/null 2>&1; then
    echo "[repro_eval] ERROR: no vLLM server on 127.0.0.1:8000 and vllm is not installed in this container." >&2
    echo "[repro_eval] Start halo:vllm-0.32.0-1.3.0 serving $MODEL on port 8000 first, then re-run." >&2
    exit 1
  fi
  "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --served-model-name "$MODEL" --port 8000 \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 65536 --dtype auto \
    --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --enable-auto-tool-choice \
    --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
    >"$OUT_DIR/vllm_eval.log" 2>&1 &
  VLLM_PID=$!

  for _ in $(seq 1 180); do
    if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null
fi

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_rtl \
  --backend openai --base-url http://127.0.0.1:8000/v1 --model "$MODEL" \
  --eval-jsonl "$DS_DIR/eval.jsonl" --ood-family-jsonl "$DS_DIR/ood_family.jsonl" \
  --fresh-seed 9999 --fresh-count 18 --seeds 101 202 303 \
  --max-turns 12 --temperature 0.6 --max-tokens 8192 --timeout-s 240 --concurrency 48 \
  --save-trajectories "$OUT_DIR/trajectories.jsonl" \
  --out-json "$OUT_DIR/eval_results.json" --out-md "$OUT_DIR/eval_results.md" \
  --extra-body '{"stop_token_ids": [200012]}'

PYTHONPATH="competition/halo_rtl:${PYTHONPATH:-}" python3 -m halo_rtl.eval_general \
  --base-url http://127.0.0.1:8000/v1 --model "$MODEL" \
  --out-json "$OUT_DIR/general_nonregression.json" \
  --extra-body '{"stop_token_ids": [200012]}'
