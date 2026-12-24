#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_hetero.py

Second-round (R2) re-training on the heterogeneous modulus-field benchmarks
(smooth and rough log-normal E(x)), with the normalized models of
r2_common.py (referee comment 1), and the anchoring and material-representation
experiments of referee comment 3.

Data and split are those of R1 (route_b.py): the training pool of the .npz is
split 80/20 into training and validation with split seed 42 (1600 / 400), the
400 test cases are evaluated once, at the checkpoint with the lowest validation
error (epoch 0 included).

Models
  spec      spectral DeepONet, sine trunk (M modes); branch input = standardized
            [sine features of f (2M), cosine features of log E (P)]; output =
            standardized sine coefficients of u
  anchored  the same branch started at the least-squares map from those
            features to the coefficients (zero-initialized MLP correction);
            its epoch-0 error is the error of the least-squares initialization
  cnn       spectral DeepONet whose branch encodes (f_x, f_y, log E) on the
            grid with a small convolutional network before the MLP: a local
            material encoder in place of the global cosine projection
  fno       Li-style FNO (padding, pointwise normalizers) on (f_x, f_y, E)

Data loss: standardized coefficients (--loss coef_std, every mode weighted
equally) or scale-free field L2 (--loss field, each mode weighted by its size)
for the spectral models; relative L2 for the FNO.
Residual: variable-coefficient Navier-Cauchy residual (route_b.hetero_residual_mse)
divided by the mean square forcing, weight --w_pde.

    python r2_hetero.py --data data/hetero_field.npz --model spec --trunk 32 --w_pde 0.1 --out r.json
"""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cmame_extended_study as st
from cmame_extended_study import PhysicsConfig, build_modes, set_seed, get_device
import r2_common as rc
import route_b as rb


def cos_modes(P):
    """P lowest-order cosine modes cos(i pi x) cos(j pi y), ordered by i^2+j^2,
    (0,0) first (as route_b.build_cos_modes, without its i, j < 8 limit)."""
    n = int(math.ceil(math.sqrt(P))) + 4
    c = sorted([(i, j) for i in range(n) for j in range(n)], key=lambda t: (t[0]**2 + t[1]**2, t[0], t[1]))
    return c[:P]


class CosProjector(nn.Module):
    def __init__(self, modes, grid):
        super().__init__()
        res = grid.shape[0]; h = 1.0 / (res - 1)
        w = torch.ones(res); w[0] = w[-1] = 0.5
        P = (w[:, None] * w[None, :] * h * h)[..., None] * rb.cosine_basis(grid, modes)
        self.register_buffer("P", P.reshape(res * res, -1))

    def forward(self, field):                         # [B,res,res]
        return field.reshape(field.shape[0], -1) @ self.P


class SpecE(nn.Module):
    """Branch on standardized [sine(f), cosine(log E)] features -> standardized
    sine coefficients; optional least-squares anchor; optional CNN encoder."""

    def __init__(self, modes, P, phys, f, E, u, hidden=192, depth=4,
                 anchored=False, cnn=False, ridge=1e-8, norm="feature"):
        super().__init__()
        self.modes, self.M, self.cnn = modes, len(modes), cnn
        grid = st.make_grid(phys.res)
        self.register_buffer("phi", st.sine_basis(grid, modes))
        self.sproj = rc.SineProjector(modes, grid)
        self.cproj = CosProjector(cos_modes(P), grid)
        self.cout = rc.Standardizer(rc.sine_coefficients(u, modes, grid), scale=norm)
        if cnn:
            x = self._grid_input(f, E)
            self.gin = rc.PointwiseNormalizer(x)
            self.enc = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.GELU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),     # 15x15
                nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),     # 8x8
                nn.Conv2d(64, 32, 1), nn.GELU(), nn.Flatten())            # 2048
            n_in = 32 * ((phys.res + 3) // 4) ** 2
        else:
            self.fin = rc.Standardizer(self._feats(f, E), scale=norm)
            n_in = self.fin.mean.numel()
        self.branch = st.MLP(n_in, 2 * self.M, hidden, depth)
        self.anchored = anchored
        if anchored:
            last = [m for m in self.branch.modules() if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
            X = self._feats(f, E).double().numpy()
            Y = rc.sine_coefficients(u, modes, grid).double().numpy()
            Xb = np.hstack([X, np.ones((X.shape[0], 1))])
            Wb = np.linalg.solve(Xb.T @ Xb + ridge * np.eye(Xb.shape[1]), Xb.T @ Y)
            self.lin = nn.Linear(X.shape[1], 2 * self.M)
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor(Wb[:-1].T, dtype=torch.float32))
                self.lin.bias.copy_(torch.tensor(Wb[-1], dtype=torch.float32))

    @staticmethod
    def _grid_input(f, E):
        return torch.cat([f, torch.log(E.clamp_min(1e-6))[..., None]], -1)

    def _feats(self, f, E):
        return torch.cat([self.sproj(f), self.cproj(torch.log(E.clamp_min(1e-6)))], 1)

    def coeffs(self, f, E):
        if self.cnn:
            z = self.branch(self.enc(self.gin.encode(self._grid_input(f, E)).permute(0, 3, 1, 2)))
            return self.cout.decode(z)
        feats = self._feats(f, E)
        z = self.branch(self.fin.encode(feats))
        if self.anchored:
            return self.lin(feats) + self.cout.std * z
        return self.cout.decode(z)

    def reconstruct(self, c):
        M = self.M
        return torch.stack([torch.einsum("nm,ijm->nij", c[:, :M], self.phi),
                            torch.einsum("nm,ijm->nij", c[:, M:], self.phi)], -1)

    def forward(self, f, E):
        return self.reconstruct(self.coeffs(f, E))


class FNOE(nn.Module):
    def __init__(self, f, E, u, **kw):
        super().__init__()
        self.net = rc.NormFNO(torch.cat([f, E[..., None]], -1), u, **kw)

    def forward(self, f, E):
        return self.net(torch.cat([f, E[..., None]], -1))


def load_split(path, val_frac=0.20, split_seed=42):
    """R1's split: training pool 80/20 into training and validation."""
    f_tr, E_tr, u_tr, f_te, E_te, u_te = rb.load_data(path)
    perm = np.random.default_rng(split_seed).permutation(f_tr.shape[0])
    nval = int(round(val_frac * f_tr.shape[0]))
    vi, ti = perm[:nval], perm[nval:]
    return ((f_tr[ti], E_tr[ti], u_tr[ti]), (f_tr[vi], E_tr[vi], u_tr[vi]), (f_te, E_te, u_te))


def build(a, phys, f_tr, E_tr, u_tr):
    if a.model == "fno":
        return FNOE(f_tr, E_tr, u_tr, modes=a.fno_modes, width=a.fno_width, n_layers=4,
                    padding=a.fno_padding)
    return SpecE(build_modes(a.trunk), a.cos_modes, phys, f_tr, E_tr, u_tr, a.hidden, a.depth,
                 anchored=(a.model == "anchored"), cnn=(a.model == "cnn"),
                 norm=getattr(a, "norm", "feature"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=["spec", "anchored", "cnn", "fno"])
    ap.add_argument("--loss", default="coef_std", choices=["coef_std", "field", "rel"])
    ap.add_argument("--norm", default="feature", choices=["feature", "global", "none"])
    ap.add_argument("--trunk", type=int, default=16)
    ap.add_argument("--cos_modes", type=int, default=16)
    ap.add_argument("--w_pde", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--fno_width", type=int, default=32)
    ap.add_argument("--fno_modes", type=int, default=12)
    ap.add_argument("--fno_padding", type=int, default=9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_epochs", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=10)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n_reductions", type=int, default=6)
    ap.add_argument("--val_frac", type=float, default=0.20)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--n_train", type=int, default=None, help="subsample (smoke tests)")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model == "fno":
        a.loss = "rel"
    dev = get_device(a.device)
    phys = PhysicsConfig()
    (f_tr, E_tr, u_tr), (f_va, E_va, u_va), (f_te, E_te, u_te) = load_split(a.data, a.val_frac, a.split_seed)
    if a.n_train:
        f_tr, E_tr, u_tr = f_tr[:a.n_train], E_tr[:a.n_train], u_tr[:a.n_train]

    set_seed(a.seed)
    modes = build_modes(a.trunk)
    grid = st.make_grid(phys.res)
    m = build(a, phys, f_tr, E_tr, u_tr).to(dev)
    fd, Ed, ud = f_tr.to(dev), E_tr.to(dev), u_tr.to(dev)
    if a.model != "fno":
        c_tr = rc.sine_coefficients(u_tr, modes, grid).to(dev)
    f2 = torch.mean(fd[:, 2:-2, 2:-2, :] ** 2)

    def step_loss(model, idx):
        fb, Eb = fd[idx], Ed[idx]
        if a.model == "fno":
            pred = model(fb, Eb)
            loss = rc.rel_l2_loss(pred, ud[idx])
        else:
            c = model.coeffs(fb, Eb)
            pred = model.reconstruct(c)
            if a.loss == "field":       # scale-free field L2: each mode weighted by its size
                loss = torch.mean((pred - ud[idx]) ** 2) / torch.mean(ud[idx] ** 2)
            else:                       # standardized coefficients: every mode weighted equally
                loss = torch.mean(((c - c_tr[idx]) / model.cout.std) ** 2)
        if a.w_pde > 0:
            loss = loss + a.w_pde * rb.hetero_residual_mse(pred, fb, Eb, phys.h) / f2
        return loss

    @torch.no_grad()
    def predict(model, f, E):
        model.eval()
        return torch.cat([model(f[i:i + 200].to(dev), E[i:i + 200].to(dev)).cpu()
                          for i in range(0, f.shape[0], 200)], 0)

    val_fn = lambda model: float(st.relative_l2(predict(model, f_va, E_va), u_va))
    init_val = val_fn(m)
    init_test = float(st.relative_l2(predict(m, f_te, E_te), u_te)) if a.model == "anchored" else None
    m, info = rc.train_plateau(m, step_loss, fd.shape[0], val_fn, lr=a.lr, batch=a.batch,
                               max_epochs=a.max_epochs, eval_every=a.eval_every,
                               patience=a.patience, n_reductions=a.n_reductions,
                               seed=a.seed, dev=dev, log_every=500,
                               tag=f"{a.model}/M{a.trunk}/P{a.cos_modes}/w{a.w_pde}/s{a.seed}")
    m = m.cpu(); dev = torch.device("cpu")
    test = rb.evaluate(m, f_te, E_te, u_te, phys, "cpu")
    up = predict(m, f_te, E_te)
    per_case = ((up - u_te).flatten(1).norm(dim=1) / u_te.flatten(1).norm(dim=1)).tolist()
    rec = dict(script="r2_hetero.py", args=vars(a), n_train=int(f_tr.shape[0]),
               n_val=int(f_va.shape[0]), n_test=int(f_te.shape[0]),
               init_val_error=init_val, ls_init_test_error=init_test, test=test,
               per_case_test_error=per_case,
               n_params=int(sum(p.numel() for p in m.parameters())),
               subnormal_fraction=rc.subnormal_fraction(m), **info)
    if a.ckpt:
        Path(a.ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=m.state_dict(), args=vars(a)), a.ckpt)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(f"[{a.model}/M{a.trunk}/P{a.cos_modes}/w={a.w_pde}/s{a.seed}] val={info['val_error']:.4f} "
          f"test={test['rel_l2_u']:.4f} init_val={init_val:.4f} ep*={info['selected_epoch']}/"
          f"{info['epochs_run']} ({info['stop_reason']}, {info['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
