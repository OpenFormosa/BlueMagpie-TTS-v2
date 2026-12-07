#!/bin/bash
# launch.sh <script.py> [args]: a training script of this directory on all GPUs of this machine with torchrun.
#   NPROC (GPUs per node, default: all), NNODES / NODE_RANK / MASTER_ADDR / PORT for several machines.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
exec torchrun --nnodes=${NNODES:-1} --nproc_per_node=${NPROC:-$(nvidia-smi -L | wc -l)} --node_rank=${NODE_RANK:-0} \
  --master_addr=${MASTER_ADDR:-127.0.0.1} --master_port=${PORT:-29641} "$@"
