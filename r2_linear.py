#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_linear.py

Second-round (R2) re-training of the learned models on the manufactured
(fixed-operator) benchmark, with normalization and a training budget at which
validation error no longer decreases (referee comment 1), and the loss
variants that separate the physics residual from spectral rebalancing
(referee comment 2).

Data, split and test set are those of the R1 canonical configuration
(canonical_linear.py): 3000 training pairs (seed 42), 400 validation (seed 7),
200 test (seed 999), K = 16 modes, coefficient scale 0.04.  --nu regenerates
the same draws at another Poisson ratio; --data instead reads a FEM-generated
forcing family (gen_forcing_v2.py: f_tr/u_tr, f_va/u_va, f_te/u_te).  One run = one
model, one seed, one residual weight, one loss; the test set is evaluated once,
at the checkpoint with the lowest validation error (epoch 0 included).

Models
  plain       NormSpectral: standardized sine features in, standardized
              coefficients out
  anchored    NormAnchored: closed-form least-squares read-out plus a
              zero-initialized MLP correction on the same scaling
  fno         NormFNO: Li et al.'s reference FNO (padding 9, no activation
              after the last Fourier layer) between pointwise normalizers
  closed_form the ridge least-squares read-out (no training)

Data losses (spectral models)
  field       mean squared field error / mean squared field (scale-free L2 on
              the displacement; weights each sine coefficient equally)
  coef_std    mean squared error of standardized coefficients, i.e. each mode
              weighted by 1/std_k^2, proportional to (p^2+q^2)^2 here -- the
              same spectral weight the Navier-Cauchy residual applies
  raw         R1's loss: unscaled mean squared field error, and the unscaled
              residual mean((Lu + f)^2) (with --norm none this is R1's model)
Data loss (FNO): relative L2 per sample (Li et al.'s LpLoss).
Residual: mean((Lu + f)^2) / mean(f^2), weight --w_pde (0 = data only).

    python r2_linear.py --model plain --loss coef_std --w_pde 0 --seed 42 --out r.json
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

import cmame_extended_study as st
from cmame_extended_study import PhysicsConfig, build_modes, make_dataset, set_seed, get_device
import r2_common as rc

DATA = dict(n_train=3000, n_val=400, n_test=200, true_modes=16, coeff_scale=0.04,
            seed_train=42, seed_val=7, seed_test=999)


def boundary_violation(u):
    """Largest |u| on the boundary, averaged over samples."""
    b = torch.cat([u[:, 0].flatten(1), u[:, -1].flatten(1),
                   u[:, :, 0].flatten(1), u[:, :, -1].flatten(1)], 1)
    return float(b.abs().max(1).values.mean())


def load_data(phys, path=""):
    if path:
        z = np.load(path); t = lambda k: torch.tensor(z[k], dtype=torch.float32)
        return (t("f_tr"), t("u_tr")), (t("f_va"), t("u_va")), (t("f_te"), t("u_te"))
    d = make_dataset(DATA["n_train"], DATA["n_test"], DATA["true_modes"], DATA["coeff_scale"],
                     phys, seed_train=DATA["seed_train"], seed_test=DATA["seed_test"])
    v = make_dataset(DATA["n_val"], 1, DATA["true_modes"], DATA["coeff_scale"], phys,
                     seed_train=DATA["seed_val"], seed_test=12345)
    return ((d["train_f"], d["train_u"]), (v["train_f"], v["train_u"]),
            (d["test_f"], d["test_u"]))


def build(a, phys, modes, tr):
    if a.model == "plain":
        return rc.NormSpectral(modes, phys, tr[0], tr[1], a.hidden, a.depth, norm=getattr(a, "norm", "feature"))
    if a.model == "anchored":
        return rc.NormAnchored(modes, phys, tr[0], tr[1], a.hidden, a.depth, norm=getattr(a, "norm", "feature"))
    if a.model == "fno":
        return rc.NormFNO(tr[0], tr[1], modes=a.fno_modes, width=a.fno_width,
                          n_layers=4, padding=a.fno_padding)
    raise ValueError(a.model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["plain", "anchored", "fno", "closed_form"])
    ap.add_argument("--loss", default="coef_std", choices=["coef_std", "field", "rel", "raw"],
                    help="raw: R1's unscaled MSE on the field and on the residual")
    ap.add_argument("--norm", default="feature", choices=["feature", "global", "none"],
                    help="scaling of the spectral branch's inputs and outputs")
    ap.add_argument("--w_pde", type=float, default=0.0)
    ap.add_argument("--data", default="", help="npz of a FEM-generated forcing family")
    ap.add_argument("--nu", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--trunk", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--fno_width", type=int, default=32)
    ap.add_argument("--fno_modes", type=int, default=12)
    ap.add_argument("--fno_padding", type=int, default=9)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_epochs", type=int, default=6000)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n_reductions", type=int, default=6)
    ap.add_argument("--n_train", type=int, default=None, help="subsample the training set (smoke tests)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model == "fno":
        a.loss = "rel"
    dev = get_device(a.device)
    phys = PhysicsConfig(nu=a.nu)
    modes = build_modes(a.trunk)
    grid = st.make_grid(phys.res)
    tr, va, te = load_data(phys, a.data)
    if a.n_train:
        tr = (tr[0][:a.n_train], tr[1][:a.n_train])
    rec = dict(script="r2_linear.py", args=vars(a), data=a.data or dict(DATA, nu=a.nu),
               n_train=int(tr[0].shape[0]), n_val=int(va[0].shape[0]), n_test=int(te[0].shape[0]))

    if a.model == "closed_form":
        m = rc.NormAnchored(modes, phys, tr[0], tr[1], a.hidden, a.depth, norm=a.norm)
        rec.update(test=st.evaluate_model(m, te[0], te[1], phys, "cpu"),
                   val_error=rc.val_error(m, va[0], va[1], "cpu"))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rec, indent=1)); print("wrote", a.out); return

    set_seed(a.seed)
    m = build(a, phys, modes, tr).to(dev)
    f_tr, u_tr = tr[0].to(dev), tr[1].to(dev)
    if a.model in ("plain", "anchored"):
        c_tr = rc.sine_coefficients(tr[1], modes, grid).to(dev)
        sd = m.cout.std

    def step_loss(model, idx):
        fb, ub = f_tr[idx], u_tr[idx]
        if a.model == "fno":
            pred = model(fb)
            loss = rc.rel_l2_loss(pred, ub)
        else:
            c = model.coeffs(fb)
            pred = model.reconstruct(c)
            if a.loss == "coef_std":
                loss = torch.mean(((c - c_tr[idx]) / sd) ** 2)
            elif a.loss == "field":
                loss = torch.mean((pred - ub) ** 2) / torch.mean(ub ** 2)
            elif a.loss == "raw":
                loss = torch.mean((pred - ub) ** 2)
            else:
                loss = rc.rel_l2_loss(pred, ub)
        if a.w_pde > 0 and a.loss == "raw":
            Lu = st.fd_elasticity_operator(pred, phys)
            loss = loss + a.w_pde * torch.mean((Lu + fb[:, 1:-1, 1:-1, :]) ** 2)
        elif a.w_pde > 0:
            loss = loss + a.w_pde * rc.relative_residual(pred, fb, phys)
        return loss

    val_fn = lambda model: rc.val_error(model, va[0], va[1], dev)
    m, info = rc.train_plateau(m, step_loss, f_tr.shape[0], val_fn, lr=a.lr,
                               weight_decay=a.weight_decay, batch=a.batch,
                               max_epochs=a.max_epochs, eval_every=a.eval_every,
                               patience=a.patience, n_reductions=a.n_reductions,
                               seed=a.seed, dev=dev, log_every=200,
                               tag=f"{a.model}/{a.loss}/w{a.w_pde}/s{a.seed}")
    m = m.cpu()
    metrics = st.evaluate_model(m, te[0], te[1], phys, "cpu")
    metrics["boundary_violation"] = boundary_violation(rc.predict(m, te[0], "cpu"))
    rec.update(info, test=metrics, n_params=int(sum(p.numel() for p in m.parameters())),
               subnormal_fraction=rc.subnormal_fraction(m))
    if a.ckpt:
        Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=m.state_dict(), args=vars(a)), a.ckpt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"[{a.model}/{a.loss}/w={a.w_pde}/s{a.seed}/M{a.trunk}] val={info['val_error']:.5f} "
          f"test={metrics['disp_l2']:.5f} ep*={info['selected_epoch']}/{info['epochs_run']} "
          f"({info['stop_reason']}, {info['minutes']:.1f} min)")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
