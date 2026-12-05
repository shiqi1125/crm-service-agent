#!/usr/bin/env bash
# Serve the merged model behind an OpenAI-compatible API.
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-checkpoints/crm-qwen2.5-7b-merged}
PORT=${PORT:-8000}

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" \
  --served-model-name crm-qwen2.5-7b-lora \
  --port "$PORT" \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --enable-prefix-caching \
  --max-num-seqs 64 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90
