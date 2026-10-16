#!/bin/bash -l
# R2 calibration: runtime and plateau behaviour of the normalized models on the
# manufactured benchmark before the full sweep.  bash repo_r2/cluster/r2_cal.sh
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet
O=$PROJ/runs/r2/cal; mkdir -p $O $PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
sbatch --job-name=r2-calC --account=flowlab --partition=sporc-cpu --exclude="$EXC" \
  --cpus-per-task=4 --mem=12G --time=10:00:00 --array=0-5 \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out --wrap '
  cd '$PROJ'/repo_r2 && source '$PROJ'/venv/bin/activate && export OMP_NUM_THREADS=4
  C=("plain coef_std 0 1e-3" "plain coef_std 0.01 1e-3" "plain field 0 1e-3"
     "anchored coef_std 0 1e-3" "anchored coef_std 0 1e-4" "plain field 0.01 1e-3")
  read M L W LR <<< "${C[$SLURM_ARRAY_TASK_ID]}"
  python r2_linear.py --model $M --loss $L --w_pde $W --lr $LR --seed 42 --device cpu \
     --out '$O'/${M}_${L}_w${W}_lr${LR}_s42.json'
sbatch --job-name=r2-calG --account=flowlab --partition=tier3 --gres=gpu:a100:1 \
  --cpus-per-task=4 --mem=24G --time=06:00:00 --array=0-1 \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out --wrap '
  cd '$PROJ'/repo_r2 && source '$PROJ'/venv/bin/activate
  W=(0 0.01); w=${W[$SLURM_ARRAY_TASK_ID]}
  python r2_linear.py --model fno --w_pde $w --seed 42 --device cuda \
     --out '$O'/fno_w${w}_s42.json'
