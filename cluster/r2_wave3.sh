#!/bin/bash -l
# R2 wave 3: input/output scaling of the spectral branch as a hyperparameter
# (per-feature, global, none) on all three benchmarks, cosine-encoding variants
# under each scaling, and residual-weight grids extended past the wave-2 edge
# optima (heterogeneous FNO, manufactured small FNO, plain branch M = 32).
#   bash repo_r2/cluster/r2_wave3.sh   (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster; LG=$PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
n() { echo $(( $(wc -l < "$1") - 1 )); }
sbatch --job-name=r2w3-linC --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=12G \
  --time=12:00:00 --array=0-$(n $R/r2w3_linear_cpu.txt)%40 --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_linear.py $R/r2w3_linear_cpu.txt $PROJ/runs/r2/linear cpu
sbatch --job-name=r2w3-hetC --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=16G \
  --time=24:00:00 --array=0-$(n $R/r2w3_hetero_cpu.txt)%40 --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_hetero.py $R/r2w3_hetero_cpu.txt $PROJ/runs/r2/hetero cpu
sbatch --job-name=r2w3-hetG --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
  --time=16:00:00 --array=0-$(n $R/r2w3_hetero_gpu.txt) --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_hetero.py $R/r2w3_hetero_gpu.txt $PROJ/runs/r2/hetero cuda
sbatch --job-name=r2w3-nlG --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
  --time=16:00:00 --array=0-$(n $R/r2w3_nonlinear_gpu.txt) --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_nonlinear.py $R/r2w3_nonlinear_gpu.txt $PROJ/runs/r2/nonlinear cuda
sbatch --job-name=r2w3-linG --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
  --time=16:00:00 --array=0-$(n $R/r2w3_linear_gpu.txt) --output=$LG/%x-%A_%a.out \
  $R/r2_task.sh r2_linear.py $R/r2w3_linear_gpu.txt $PROJ/runs/r2/linear cuda
