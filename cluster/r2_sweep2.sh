#!/bin/bash -l
# R2 heterogeneous (smooth, rough) and finite-strain re-training.
#   bash repo_r2/cluster/r2_sweep2.sh      (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster
mkdir -p $PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
n() { wc -l < "$1"; }
sbatch --job-name=r2-hetC --account=flowlab --partition=sporc-cpu --exclude="$EXC" \
  --cpus-per-task=4 --mem=16G --time=24:00:00 --array=0-$(( $(n $R/r2_hetero_cpu.txt)-1 ))%40 \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out $R/r2_task.sh r2_hetero.py $R/r2_hetero_cpu.txt $PROJ/runs/r2/hetero cpu
sbatch --job-name=r2-hetG --account=flowlab --partition=tier3 --gres=gpu:a100:1 \
  --cpus-per-task=4 --mem=32G --time=16:00:00 --array=0-$(( $(n $R/r2_hetero_gpu.txt)-1 )) \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out $R/r2_task.sh r2_hetero.py $R/r2_hetero_gpu.txt $PROJ/runs/r2/hetero cuda
sbatch --job-name=r2-nlG --account=flowlab --partition=tier3 --gres=gpu:a100:1 \
  --cpus-per-task=4 --mem=32G --time=16:00:00 --array=0-$(( $(n $R/r2_nonlinear_gpu.txt)-1 )) \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out $R/r2_task.sh r2_nonlinear.py $R/r2_nonlinear_gpu.txt $PROJ/runs/r2/nonlinear cuda
