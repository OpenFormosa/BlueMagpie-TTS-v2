#!/bin/bash
# zh2tw_serve.sh <model> [port=8765] [gpu=0]: an OpenAI-compatible server (vLLM) for the Mandarin -> written-Taiwanese rewrite.
# Any instruction-following LLM that writes Taiwanese Han characters can be used; start the engine with ZH2TW_URL=http://<host>:<port>.
export CUDA_VISIBLE_DEVICES=${3:-0}
exec vllm serve "${1:?model path or id}" --served-model-name zh2tw --host 0.0.0.0 --port ${2:-8765} --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.9 --max-num-seqs 64
