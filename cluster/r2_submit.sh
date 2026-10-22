#!/bin/bash -l
# Submit one R2 run list as a job array.
#   bash repo_r2/cluster/r2_submit.sh <job name> <list in cluster/> <script.py> <run folder> <cpu|gpu>
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; R=$PROJ/repo_r2/cluster; LG=$PROJ/runs/r2/logs
EXC="skl-a-[02-03,21-24,27,61-64]"
NAME=$1; LIST=$R/$2; SCRIPT=$3; OUT=$PROJ/runs/r2/$4; KIND=$5
N=$(( $(wc -l < "$LIST") - 1 ))
if [ "$KIND" = gpu ]; then
  sbatch --job-name=$NAME --account=flowlab --partition=tier3 --gres=gpu:a100:1 --cpus-per-task=4 --mem=32G \
    --time=16:00:00 --array=0-$N --output=$LG/%x-%A_%a.out $R/r2_task.sh $SCRIPT $LIST $OUT cuda
else
  sbatch --job-name=$NAME --account=flowlab --partition=sporc-cpu --exclude="$EXC" --cpus-per-task=4 --mem=12G \
    --time=12:00:00 --array=0-$N%40 --output=$LG/%x-%A_%a.out $R/r2_task.sh $SCRIPT $LIST $OUT cpu
fi
