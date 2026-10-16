#!/bin/bash -l
# R2 referee comment 1(ii): validate the FNO on Li et al.'s Darcy benchmark.
# Usage (from the project root):  bash repo_r2/cluster/r2_darcy.sh
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet
mkdir -p $PROJ/runs/r2/logs $PROJ/runs/r2/darcy $PROJ/data_darcy
EXC="skl-a-[02-03,21-24,27,61-64]"
G=$(sbatch --parsable --job-name=r2-darcyGen --account=flowlab --partition=sporc-cpu \
  --exclude="$EXC" --cpus-per-task=16 --mem=48G --time=01:30:00 \
  --output=$PROJ/runs/r2/logs/%x-%j.out --wrap "
  cd $PROJ/repo_r2 && source $PROJ/venv/bin/activate && export OMP_NUM_THREADS=1 &&
  python r2_darcy.py gen --n 1100 --workers 16 --out $PROJ/data_darcy/darcy_li2021_recipe.npz")
echo "gen job $G"
sbatch --dependency=afterok:$G --job-name=r2-darcyFNO --account=flowlab --partition=tier3 \
  --gres=gpu:a100:1 --cpus-per-task=4 --mem=24G --time=02:00:00 --array=0-2 \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out --wrap '
  cd '$PROJ'/repo_r2 && source '$PROJ'/venv/bin/activate
  S=(85 85 141); P=(9 0 9); i=$SLURM_ARRAY_TASK_ID
  python r2_darcy.py train --data '$PROJ'/data_darcy/darcy_li2021_recipe.npz --s ${S[$i]} \
     --padding ${P[$i]} --out '$PROJ'/runs/r2/darcy/fno_s${S[$i]}_pad${P[$i]}.json'
