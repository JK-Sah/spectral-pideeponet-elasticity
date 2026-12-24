#!/bin/bash
# One R2 run on an OSPool execution point, inside the r2_env container.
#   run_job.sh <TAG>
# The run's full command line is the line of jobs.txt that starts with TAG:
#   TAG SCRIPT MODEL LOSS M W LR SEED [extra args, data files as bare names]
# Outputs TAG.json and TAG.pt land in the job's top directory, from where
# HTCondor returns them.
set -euo pipefail
TAG=$1
tar xzf code.tar.gz
LINE=$(grep -m1 "^$TAG " jobs.txt)
read -r _ SCRIPT MODEL LOSS M W LR S EXTRA <<< "$LINE"
DEV=cpu
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then DEV=cuda; fi
echo "run $TAG on $(hostname) device=$DEV threads=${OMP_NUM_THREADS:-unset}"
python3 code/$SCRIPT --model $MODEL --loss $LOSS --trunk $M --w_pde $W --lr $LR --seed $S ${EXTRA:-} \
    --device $DEV --ckpt "$TAG.pt" --out "$TAG.json"
