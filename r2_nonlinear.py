#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_nonlinear.py

Second-round (R2) re-training of the learned operators on the finite-strain
Neo-Hookean benchmark with the normalized models of r2_common.py (referee
comment 1), saving per-case test errors for the pairwise comparison with
POD-Galerkin (referee comment 4).

Data and split as in R1 (nonlinear_train_v2.py): the 1,987-pair training pool
is split 80/20 into training and validation with the run's seed (1590 / 397),
the 397 test pairs are evaluated once at the checkpoint with the lowest
validation error (epoch 0 included).  Supervised only: no residual.

    python r2_nonlinear.py --data data_nonlinear/nonlinear.npz --model fno --seed 111 --out r.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

import cmame_extended_study as st
from cmame_extended_study import PhysicsConfig, build_modes, set_seed, get_device
import r2_common as rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=["spec", "fno"])
    ap.add_argument("--loss", default="coef_std")
    ap.add_argument("--norm", default="feature", choices=["feature", "global", "none"])
    ap.add_argument("--trunk", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--fno_width", type=int, default=32)
    ap.add_argument("--fno_modes", type=int, default=12)
    ap.add_argument("--fno_padding", type=int, default=9)
    ap.add_argument("--w_pde", type=float, default=0.0, help="unused (supervised only)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_epochs", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n_reductions", type=int, default=6)
    ap.add_argument("--val_frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=111)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model == "fno":
        a.loss = "rel"
    dev = get_device(a.device)
    z = np.load(a.data)
    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    f_all, u_all, f_te, u_te = t(z["f_tr"]), t(z["u_tr"]), t(z["f_te"]), t(z["u_te"])
    perm = np.random.default_rng(a.seed).permutation(f_all.shape[0])
    n_val = int(round(a.val_frac * f_all.shape[0]))
    vi, ti = perm[:n_val], perm[n_val:]
    f_tr, u_tr, f_va, u_va = f_all[ti], u_all[ti], f_all[vi], u_all[vi]
    if a.n_train:
        f_tr, u_tr = f_tr[:a.n_train], u_tr[:a.n_train]
    phys = PhysicsConfig(res=f_tr.shape[1], nu=0.30)
    set_seed(a.seed)
    modes = build_modes(a.trunk)
    if a.model == "fno":
        m = rc.NormFNO(f_tr, u_tr, modes=a.fno_modes, width=a.fno_width, n_layers=4,
                       padding=a.fno_padding)
    else:
        m = rc.NormSpectral(modes, phys, f_tr, u_tr, a.hidden, a.depth, norm=a.norm)
    m = m.to(dev)
    fd, ud = f_tr.to(dev), u_tr.to(dev)
    if a.model == "spec":
        c_tr = rc.sine_coefficients(u_tr, modes, st.make_grid(phys.res)).to(dev)

    def step_loss(model, idx):
        if a.model == "fno":
            return rc.rel_l2_loss(model(fd[idx]), ud[idx])
        c = model.coeffs(fd[idx])
        if a.loss == "field":
            pred = model.reconstruct(c)
            return torch.mean((pred - ud[idx]) ** 2) / torch.mean(ud[idx] ** 2)
        return torch.mean(((c - c_tr[idx]) / model.cout.std) ** 2)

    val_fn = lambda model: rc.val_error(model, f_va, u_va, dev)
    m, info = rc.train_plateau(m, step_loss, fd.shape[0], val_fn, lr=a.lr, batch=a.batch,
                               max_epochs=a.max_epochs, eval_every=a.eval_every,
                               patience=a.patience, n_reductions=a.n_reductions,
                               seed=a.seed, dev=dev, log_every=500, tag=f"{a.model}/s{a.seed}")
    m = m.cpu()
    up = rc.predict(m, f_te, "cpu")
    per_case = ((up - u_te).flatten(1).norm(dim=1) / u_te.flatten(1).norm(dim=1)).tolist()
    rec = dict(script="r2_nonlinear.py", args=vars(a), n_train=int(f_tr.shape[0]),
               n_val=int(f_va.shape[0]), n_test=int(f_te.shape[0]),
               test_error=float(np.mean(per_case)), per_case_test_error=per_case,
               n_params=int(sum(p.numel() for p in m.parameters())),
               subnormal_fraction=rc.subnormal_fraction(m), **info)
    if a.ckpt:
        Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=m.state_dict(), args=vars(a)), a.ckpt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"[{a.model}/s{a.seed}] val={info['val_error']:.4f} test={rec['test_error']:.4f} "
          f"ep*={info['selected_epoch']}/{info['epochs_run']} ({info['stop_reason']}, "
          f"{info['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
