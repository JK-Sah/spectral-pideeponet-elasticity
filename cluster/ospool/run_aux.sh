#!/bin/bash
# Non-training jobs on an OSPool execution point, inside the r2_env container.
#   run_aux.sh gen <bumps|patch>        regenerate a non-sine forcing family
#   run_aux.sh timing <bench> <rep>     time one benchmark (linear, smooth, rough, nonlinear)
set -euo pipefail
tar xzf code.tar.gz
case $1 in
  gen)
    python3 code/gen_forcing_v2.py --kind $2 --out_dir . --res_out . ;;
  timing)
    B=$2; R=$3; OUT=timing_${B}_rep${R}.json
    case $B in
      linear)    python3 code/r2_timing_linear.py --ckpts ckpts_linear.json --threads 4 --out $OUT ;;
      smooth)    python3 code/r2_timing_hetero.py --data hetero_smooth.npz --ckpts ckpts_smooth.json --threads 4 --out $OUT ;;
      rough)     python3 code/r2_timing_hetero.py --data hetero_rough.npz --ckpts ckpts_rough.json --threads 4 --out $OUT ;;
      nonlinear) python3 code/r2_timing_nonlinear.py --data nonlinear.npz --ckpts ckpts_nonlinear.json --threads 4 \
                   --n0 1 2 3 6 --ranks 4 8 16 24 32 48 64 96 128 --out $OUT ;;
    esac
    python3 - "$OUT" <<'PY'
import json, platform, sys
p = sys.argv[1]; d = json.load(open(p))
d["host"] = dict(node=platform.node(), cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(" :\t"))
json.dump(d, open(p, "w"), indent=1)
PY
    ;;
esac
