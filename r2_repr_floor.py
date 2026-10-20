#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_repr_floor.py

Representation floor of the sine trunk on the heterogeneous benchmarks
(referee minor comment 3): the relative L2 error of the projection of each
true test displacement onto the first M sine modes per component, averaged
over the 400 test cases.  No method that outputs this expansion can do better.

    python r2_repr_floor.py --smooth data/hetero_smooth.npz --rough data/hetero_rough.npz \
        --out results_revision/r2/repr_floor_hetero.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

import cmame_extended_study as st
from cmame_extended_study import build_modes
import r2_common as rc


def floor(u, M):
    grid = st.make_grid(u.shape[1]); modes = build_modes(M)
    c = rc.sine_coefficients(u, modes, grid); phi = st.sine_basis(grid, modes)
    rec = torch.stack([torch.einsum("nm,ijm->nij", c[:, :M], phi),
                       torch.einsum("nm,ijm->nij", c[:, M:], phi)], -1)
    return float(((rec - u).flatten(1).norm(dim=1) / u.flatten(1).norm(dim=1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smooth", required=True)
    ap.add_argument("--rough", required=True)
    ap.add_argument("--M", type=int, nargs="+", default=[16, 32, 64, 100, 144, 256])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for field, path in (("smooth", a.smooth), ("rough", a.rough)):
        u = torch.tensor(np.load(path)["u_te"], dtype=torch.float32)
        out[field] = {str(M): floor(u, M) for M in a.M}
        print(field, {M: round(v, 4) for M, v in out[field].items()})
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
