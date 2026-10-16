#!/bin/bash -l
# R2 manufactured benchmark: every learned model under the normalized protocol,
# 3 seeds, residual-weight grid (chosen later on validation), loss ablation (M2),
# anchored learning-rate variants (M3).  Configs: cluster/r2_linear_{cpu,gpu}.txt
#   bash repo_r2/cluster/r2_linear_sweep.sh      (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster
O=$PROJ/runs/r2/linear; mkdir -p $O/ckpt $PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
NC=$(wc -l < $R/r2_linear_cpu.txt); NG=$(wc -l < $R/r2_linear_gpu.txt)
sbatch --job-name=r2-linC --account=flowlab --partition=sporc-cpu --exclude="$EXC" \
  --cpus-per-task=4 --mem=12G --time=12:00:00 --array=0-$((NC-1))%40 \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out $R/r2_task.sh r2_linear.py $R/r2_linear_cpu.txt $O cpu
sbatch --job-name=r2-linG --account=flowlab --partition=tier3 --gres=gpu:a100:1 \
  --cpus-per-task=4 --mem=24G --time=10:00:00 --array=0-$((NG-1)) \
  --output=$PROJ/runs/r2/logs/%x-%A_%a.out $R/r2_task.sh r2_linear.py $R/r2_linear_gpu.txt $O cuda
