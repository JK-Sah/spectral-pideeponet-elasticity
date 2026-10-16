#!/bin/bash -l
# One R2 run per array task.   r2_task.sh <script.py> <config list> <out dir> <device>
# Each line of the list: MODEL LOSS M W LR SEED [extra args for the script]
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet
SCRIPT=$1; LIST=$2; O=$3; DEVICE=$4
cd $PROJ/repo_r2 && source $PROJ/venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$LIST")
read MODEL LOSS M W LR S EXTRA <<< "$LINE"
TAG=${MODEL}_${LOSS}_M${M}_w${W}_lr${LR}_s${S}$(echo "${EXTRA:-}" | sed 's/--fno_width /_wd/;s/ --fno_modes /_md/;s/ //g')
mkdir -p "$O/ckpt"
if [ -f "$O/$TAG.json" ]; then echo "exists $TAG"; exit 0; fi
echo "task $SLURM_ARRAY_TASK_ID: $LINE -> $TAG on $(hostname)"
python $SCRIPT --model $MODEL --loss $LOSS --trunk $M --w_pde $W --lr $LR --seed $S ${EXTRA:-} \
   --device $DEVICE --ckpt "$O/ckpt/$TAG.pt" --out "$O/$TAG.json"
