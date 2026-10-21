#!/bin/bash -l
# R2 wave 5: why R1's data-only branch failed -- R1's unscaled MSE losses with
# and without weight decay, with and without the residual (own run folder) --
# and two residual-weight grids extended past their edge optimum.
#   bash repo_r2/cluster/r2_wave5.sh   (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster; LG=$PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
n() { echo $(( $(wc -l < "$1") - 1 )); }
for spec in "r2w5-mech r2w5_r1mech_cpu.txt r1mech" "r2w5-linC r2w5_linear_cpu.txt linear"; do
  set -- $spec
  sbatch --job-name=$1 --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=12G \
    --time=12:00:00 --array=0-$(n $R/$2)%40 --output=$LG/%x-%A_%a.out \
    $R/r2_task.sh r2_linear.py $R/$2 $PROJ/runs/r2/$3 cpu
done
