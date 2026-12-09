#!/usr/bin/env bash
set -euo pipefail

# Single-node 4x GPU training launcher for Track ft-gpt-oss (1 vLLM server + 3 ZeRO-2 trainer ranks).
# Reuses an already-running vLLM container on 127.0.0.1:8000 if healthy (standard Halo two-container flow).
# Usage: bash competition/halo_rtl/scripts/repro_train.sh [config_yaml] [hf_dataset_file] [output_dir]

CONFIG="${1:-competition/halo_rtl/configs/gptoss-20b-rtl-grpo-1bit.yaml}"
DATASET_FILE="${2:-train_clean_114.jsonl}"
OUTPUT_DIR="${3:-./outputs/ft-gpt-oss}"
HF_DATASET_REPO="${HF_DATASET_REPO:-valtteri-hashlist/halo-rtl-cleanroom}"
MODEL="${MODEL:-unsloth/gpt-oss-20b-BF16}"
TRAIN_GPUS="${TRAIN_GPUS:-1,2,3}"
VLLM_PYTHON="${VLLM_PYTHON:-/opt/vllm_venv/bin/python3}"
if [ ! -x "$VLLM_PYTHON" ]; then
  VLLM_PYTHON="python3"
fi

if ! command -v verilator >/dev/null 2>&1 || ! command -v iverilog >/dev/null 2>&1 || ! command -v yosys >/dev/null 2>&1; then
  apt-get update && apt-get install -y --no-install-recommends verilator iverilog yosys
fi

DATA_DIR="$(mktemp -d /tmp/halo-rtl-train-XXXXXX)"
LOCAL_DATASET="$DATA_DIR/$DATASET_FILE"
python3 - "$HF_DATASET_REPO" "$DATASET_FILE" "$LOCAL_DATASET" <<'PY'
import shutil, sys
from huggingface_hub import hf_hub_download
repo, filename, dst = sys.argv[1], sys.argv[2], sys.argv[3]
src = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
shutil.copyfile(src, dst)
PY

VLLM_PID=""
cleanup() {
  if [ -n "$VLLM_PID" ] && kill -0 "$VLLM_PID" 2>/dev/null; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  rm -rf "$DATA_DIR"
}
trap cleanup EXIT

if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "[repro_train] Reusing healthy vLLM server already listening on 127.0.0.1:8000"
else
  if ! "$VLLM_PYTHON" -c "import vllm" >/dev/null 2>&1; then
    echo "[repro_train] ERROR: no vLLM server on 127.0.0.1:8000 and vllm is not installed in this container." >&2
    echo "[repro_train] Start halo:vllm-0.32.0-1.3.0 on GPU 0 first (port 8000), then re-run this script." >&2
    exit 1
  fi
  CUDA_VISIBLE_DEVICES=0 "$VLLM_PYTHON" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 --max-model-len 49152 --dtype auto \
    --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
    --weight-transfer-config '{"backend": "nccl"}' \
    --moe-backend triton --enable-return-routed-experts \
    --return-tokens-as-token-ids --logprobs-mode processed_logprobs \
    --enable-prefix-caching --enable-auto-tool-choice \
    --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
    >"$DATA_DIR/vllm.log" 2>&1 &
  VLLM_PID=$!

  for _ in $(seq 1 180); do
    if curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  curl -sf --max-time 5 http://127.0.0.1:8000/health >/dev/null
fi

TMP_CONFIG="$DATA_DIR/train_config.yaml"
sed "s|/mnt/halo/rl_datasets/[^[:space:]]*|$LOCAL_DATASET|g" "$CONFIG" > "$TMP_CONFIG"

IFS=',' read -ra _TRAIN_ARR <<< "$TRAIN_GPUS"
NPROC="${#_TRAIN_ARR[@]}"
CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" torchrun --nproc_per_node="$NPROC" --master_port=29510 \
  competition/halo_rtl/train_rtl.py "$TMP_CONFIG" \
  --output_dir="$OUTPUT_DIR" \
  --report_to=none
