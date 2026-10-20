#!/bin/bash -l
# R2 wave 4: the linear side experiments under the R2 protocol -- non-sine
# forcing families (FEM-generated), Poisson-ratio sweep, out-of-distribution
# trunk ablation (M = 24) and training-set size -- each in its own run folder.
#   bash repo_r2/cluster/r2_wave4.sh   (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster; LG=$PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
n() { echo $(( $(wc -l < "$1") - 1 )); }
cpu() {   # name list outdir
  sbatch --job-name=$1 --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=12G \
    --time=12:00:00 --array=0-$(n $R/$2)%40 --output=$LG/%x-%A_%a.out \
    $R/r2_task.sh r2_linear.py $R/$2 $PROJ/runs/r2/$3 cpu
}
gpu() {
  sbatch --job-name=$1 --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
    --time=16:00:00 --array=0-$(n $R/$2) --output=$LG/%x-%A_%a.out \
    $R/r2_task.sh r2_linear.py $R/$2 $PROJ/runs/r2/$3 cuda
}
cpu r2w4-forC r2w4_forcing_cpu.txt forcing
gpu r2w4-forG r2w4_forcing_gpu.txt forcing
cpu r2w4-nuC  r2w4_nusweep_cpu.txt nusweep
cpu r2w4-oodC r2w4_ood_cpu.txt ood
cpu r2w4-nC   r2w4_nsize_cpu.txt nsize
gpu r2w4-nG   r2w4_nsize_gpu.txt nsize
