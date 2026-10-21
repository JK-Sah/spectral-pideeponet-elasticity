#!/bin/bash -l
# R2 timing and checkpoint evaluation, one exclusive node per benchmark, four
# threads for every library (referee comment 5).  Needs the checkpoint lists
# written by r2_select_ckpts.py, synced to runs/r2/ckpts/.
#   bash repo_r2/cluster/r2_timing.sh [lin sm ro nl]   (from the project root)
set -euo pipefail
PROJ=/shared/rc/whiskers/JK/cmame_pideeponet; LG=$PROJ/runs/r2/logs; CK=$PROJ/runs/r2/ckpts; T=$PROJ/runs/r2/timing
mkdir -p $T
EXC="skl-a-[02-03,21-24,27,61-64]"
WANT=" ${*:-lin sm ro nl} "   # which jobs: lin sm ro nl (default all)
job() {   # name minutes command
  [[ "$WANT" == *" ${1#r2-t} "* ]] || return 0
  sbatch --job-name=$1 --account=flowlab --partition=sporc-cpu --exclude="$EXC" --exclusive \
    --cpus-per-task=4 --mem=32G --time=$2 --output=$LG/%x-%j.out \
    --wrap="cd $PROJ/repo_r2 && source $PROJ/venv/bin/activate && export OMP_NUM_THREADS=4 && $3"
}
job r2-tlin 03:00:00 "python r2_timing_linear.py --ckpts $CK/linear_timing.json --threads 4 --out $T/linear.json && python r2_eval_linear.py --ckpts $CK/linear_eval.json --out $T/linear_extras.json"
job r2-tsm 04:00:00 "python r2_timing_hetero.py --data $PROJ/data/hetero_field.npz --ckpts $CK/smooth_timing.json --threads 4 --out $T/smooth.json"
job r2-tro 04:00:00 "python r2_timing_hetero.py --data $PROJ/data_rough/hetero_field.npz --ckpts $CK/rough_timing.json --threads 4 --out $T/rough.json"
job r2-tnl 06:00:00 "python r2_timing_nonlinear.py --data $PROJ/data_nonlinear/nonlinear.npz --ckpts $CK/nonlinear_timing.json --threads 4 --out $T/nonlinear.json"
