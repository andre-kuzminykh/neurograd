#!/bin/sh
# written by syntropy.train; quantizing and serving are run by you
set -e
# needs a checkout of llama.cpp (https://github.com/ggml-org/llama.cpp), built, in $LLAMA_CPP
python "$LLAMA_CPP/convert_hf_to_gguf.py" runs/instinct-sft/merged --outtype bf16 --outfile runs/instinct-sft/model-bf16.gguf
"$LLAMA_CPP/build/bin/llama-quantize" runs/instinct-sft/model-bf16.gguf runs/instinct-sft/model-q4_k_m.gguf Q4_K_M
"$LLAMA_CPP/build/bin/llama-server" -m runs/instinct-sft/model-q4_k_m.gguf --alias instinct --port 8081 --jinja
