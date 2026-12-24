#!/bin/bash -l
# R2 wave 2: field-L2 loss for the spectral models on solver-generated data
# (heterogeneous, rough, finite strain), extended residual-weight grids where
# wave 1 selected an edge value, and field-loss variants on the manufactured
# benchmark.   bash repo_r2/cluster/r2_wave2.sh   (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster; LG=$PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
n() { echo $(( $(wc -l < "$1") - 1 )); }
sbatch --job-name=r2w2-hetC --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=16G \
  --time=24:00:00 --array=0-$(n $R/r2w2_hetero_cpu.txt)%40 --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_hetero.py $R/r2w2_hetero_cpu.txt $PROJ/runs/r2/hetero cpu
sbatch --job-name=r2w2-hetG --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
  --time=16:00:00 --array=0-$(n $R/r2w2_hetero_gpu.txt) --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_hetero.py $R/r2w2_hetero_gpu.txt $PROJ/runs/r2/hetero cuda
sbatch --job-name=r2w2-nlG --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
  --time=16:00:00 --array=0-$(n $R/r2w2_nonlinear_gpu.txt) --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_nonlinear.py $R/r2w2_nonlinear_gpu.txt $PROJ/runs/r2/nonlinear cuda
sbatch --job-name=r2w2-linC --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=12G \
  --time=12:00:00 --array=0-$(n $R/r2w2_linear_cpu.txt)%40 --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_linear.py $R/r2w2_linear_cpu.txt $PROJ/runs/r2/linear cpu
