#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_timing_sizes.py

Untrained checkpoints of every model size tried in the second round, one set per
benchmark, so that r2_timing_{linear,hetero,nonlinear}.py can time them.  The cost
of a query depends on the architecture and not on the values of the weights
(denormals are flushed), so the errors those scripts print for these files mean
nothing.

    python r2_timing_sizes.py --smooth hetero_smooth.npz --rough hetero_rough.npz \\
                              --nonlinear nonlinear.npz --out sizes/
writes sizes/ckpts_<bench>.json and sizes/<bench>_<name>.pt.
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

import r2_common as rc
import r2_hetero as rh
import r2_linear as rl
from cmame_extended_study import PhysicsConfig, build_modes

FNO = lambda w, m: dict(model="fno", fno_width=w, fno_modes=m)
SIZES = dict(
    linear={"plain_M16": dict(model="plain", trunk=16), "plain_M16_h512": dict(model="plain", trunk=16, hidden=512),
            "plain_M64": dict(model="plain", trunk=64),
            "fno": FNO(32, 12), "fno_matched": FNO(9, 14)},
    smooth={"fno": FNO(32, 12), "fno_w64m12": FNO(64, 12), "fno_w64m16": FNO(64, 16),
            "spec_M16": dict(model="spec", trunk=16), "spec_M64": dict(model="spec", trunk=64),
            "spec_M100": dict(model="spec", trunk=100), "anchored_M16": dict(model="anchored", trunk=16),
            "spec_M32": dict(model="spec", trunk=32), "spec_M32_h512": dict(model="spec", trunk=32, hidden=512),
            "cnn_M32": dict(model="cnn", trunk=32), "cnn_M32_h512": dict(model="cnn", trunk=32, hidden=512)},
    rough={"fno": FNO(32, 12), "fno_w32m16": FNO(32, 16), "fno_w32m19": FNO(32, 19), "fno_w64m12": FNO(64, 12),
           "fno_w64m16": FNO(64, 16), "fno_w64m19": FNO(64, 19),
           "spec_M100": dict(model="spec", trunk=100, hidden=256),
           "spec_M64": dict(model="spec", trunk=64, hidden=256), "spec_M64_h512": dict(model="spec", trunk=64, hidden=512),
           "cnn_M64": dict(model="cnn", trunk=64, hidden=256), "cnn_M64_h512": dict(model="cnn", trunk=64, hidden=512)},
    nonlinear={"fno": FNO(32, 12), "fno_w64m12": FNO(64, 12), "fno_w64m16": FNO(64, 16),
               "spec": dict(model="spec", hidden=256, norm="global"), "spec_h512": dict(model="spec", hidden=512, norm="global"),
               "spec_h1024": dict(model="spec", hidden=1024, norm="global")})
BASE = dict(trunk=64, hidden=192, depth=4, cos_modes=16, norm="none", fno_width=32, fno_modes=12, fno_padding=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smooth", required=True); ap.add_argument("--rough", required=True)
    ap.add_argument("--nonlinear", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.nonlinear)
    nl = [torch.tensor(z[k][:64], dtype=torch.float32) for k in ("f_tr", "u_tr")]
    for bench, sizes in SIZES.items():
        names = {}
        for name, cfg in sizes.items():
            ar = argparse.Namespace(**{**BASE, **cfg})
            torch.manual_seed(0)
            if bench == "linear":
                m = rl.build(ar, PhysicsConfig(), build_modes(ar.trunk), nl)      # shapes only
            elif bench == "nonlinear":
                m = (rc.NormFNO(*nl, modes=ar.fno_modes, width=ar.fno_width, n_layers=4, padding=ar.fno_padding)
                     if ar.model == "fno" else
                     rc.NormSpectral(build_modes(ar.trunk), PhysicsConfig(res=nl[0].shape[1], nu=0.30), *nl,
                                     ar.hidden, ar.depth, norm=ar.norm))
            else:
                (f, E, u), _, _ = rh.load_split(getattr(a, bench))
                m = rh.build(ar, PhysicsConfig(), f, E, u)
            path = out / f"{bench}_{name}.pt"
            torch.save(dict(state_dict=m.state_dict(), args=vars(ar)), path)
            names[f"{name}|s0"] = str(path)
        (out / f"ckpts_{bench}.json").write_text(json.dumps(names, indent=1))
        print(f"[{bench}] {len(names)} sizes", flush=True)


if __name__ == "__main__":
    main()
