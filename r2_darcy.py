#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_darcy.py

Validation of the R2 FNO implementation (r2_common.FNO2dRef / NormFNO) on the
standard Darcy-flow benchmark of Li et al. (2021, Fourier neural operator for
parametric PDEs, Section 5.2), referee comment 1(ii).

Data, generated with the published recipe rather than downloaded:
  a ~ psi # N(0, (-Laplacian + 9 I)^-2), zero-Neumann covariance, sampled by
      the inverse DCT exactly as in their GRF.m (alpha = 2, tau = 3);
      psi = 12 on the non-negative reals, 3 on the negative reals
  -div(a grad u) = 1 on (0,1)^2, u = 0 on the boundary, second-order finite
      differences on a 421 x 421 node grid (face coefficients by arithmetic
      averaging, as in their solve_gwf.m)
  subsampled to s = 85 (every 5th node) or s = 141 (every 3rd)
Protocol of the paper: 1000 training and 100 test samples, 500 epochs, batch
20, Adam (lr 1e-3, weight decay 1e-4), learning rate halved every 100 epochs,
relative L2 loss on the decoded output, pointwise normalization of input and
output; the test error is reported at the final epoch (no model selection).
Published FNO test error: 1.08 % at s = 85, 1.09 % at s = 141.

    python r2_darcy.py gen   --n 1100 --workers 16 --out data_darcy/darcy_r421.npz
    python r2_darcy.py train --data data_darcy/darcy_r421.npz --s 85 --padding 9 --out r.json
"""
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import idctn

N_FINE = 421


def grf(rng, s=N_FINE, alpha=2.0, tau=3.0):
    """Li et al.'s GRF.m: KL coefficients scaled by the covariance eigenvalues
    of (-Laplacian + tau^2)^-alpha with Neumann boundary conditions, inverse DCT."""
    xi = rng.standard_normal((s, s))
    k1, k2 = np.meshgrid(np.arange(s), np.arange(s), indexing="ij")
    coef = tau ** (alpha - 1) * (np.pi ** 2 * (k1 ** 2 + k2 ** 2) + tau ** 2) ** (-alpha / 2)
    L = s * coef * xi
    L[0, 0] = 0.0
    return idctn(L, norm="ortho")


def solve_darcy(a):
    """-div(a grad u) = 1, u = 0 on the boundary, 5-point FD on the node grid."""
    K = a.shape[0]; h = 1.0 / (K - 1); n = K - 2
    ae = 0.5 * (a[1:-1, 1:-1] + a[2:, 1:-1])     # face to i+1
    aw = 0.5 * (a[1:-1, 1:-1] + a[:-2, 1:-1])    # face to i-1
    an = 0.5 * (a[1:-1, 1:-1] + a[1:-1, 2:])     # face to j+1
    as_ = 0.5 * (a[1:-1, 1:-1] + a[1:-1, :-2])   # face to j-1
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [(ae + aw + an + as_).ravel()]
    for (di, dj, c) in ((1, 0, ae), (-1, 0, aw), (0, 1, an), (0, -1, as_)):
        i0, i1 = max(0, -di), n - max(0, di)
        j0, j1 = max(0, -dj), n - max(0, dj)
        rows.append(idx[i0:i1, j0:j1].ravel())
        cols.append(idx[i0 + di:i1 + di, j0 + dj:j1 + dj].ravel())
        vals.append(-c[i0:i1, j0:j1].ravel())
    A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n * n, n * n)) / h ** 2
    u = np.zeros((K, K))
    u[1:-1, 1:-1] = spla.spsolve(A, np.ones(n * n)).reshape(n, n)
    return u


def _sample(seed):
    rng = np.random.default_rng(seed)
    a = np.where(grf(rng) >= 0, 12.0, 3.0)
    return a.astype(np.float32), solve_darcy(a).astype(np.float32)


def gen(args):
    t0 = time.time()
    seeds = [args.seed0 + i for i in range(args.n)]
    with Pool(args.workers) as p:
        out = p.map(_sample, seeds, chunksize=4)
    a = np.stack([o[0] for o in out]); u = np.stack([o[1] for o in out])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    # store the subsampled fields only (85 and 141); the 421 fields are 1.5 GB
    np.savez_compressed(args.out, a85=a[:, ::5, ::5], u85=u[:, ::5, ::5],
                        a141=a[:, ::3, ::3], u141=u[:, ::3, ::3], seeds=np.array(seeds))
    print(f"generated {args.n} samples in {(time.time()-t0)/60:.1f} min -> {args.out}; "
          f"a in {{3,12}}, |u| max {np.abs(u).max():.4f}")


def train(args):
    import torch
    import r2_common as rc
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(args.data)
    a = torch.tensor(d[f"a{args.s}"])[..., None]; u = torch.tensor(d[f"u{args.s}"])[..., None]
    xtr, ytr = a[:args.ntrain], u[:args.ntrain]
    xte, yte = a[-args.ntest:], u[-args.ntest:]
    model = rc.NormFNO(xtr, ytr, modes=args.modes, width=args.width, n_layers=4,
                       padding=args.padding).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=100, gamma=0.5)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    hist = []; t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); perm = torch.randperm(args.ntrain, device=dev); tl = 0.0
        for b in range(0, args.ntrain, 20):
            i = perm[b:b + 20]
            loss = rc.rel_l2_loss(model(xtr[i]), ytr[i])
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(i)
        sch.step()
        if ep % 50 == 0 or ep == args.epochs:
            te = float(rc.rel_l2_loss(rc.predict(model, xte, dev), yte))
            hist.append((ep, tl / args.ntrain, te))
            print(f"ep {ep:4d} train={tl/args.ntrain:.5f} test={te:.5f} ({time.time()-t0:.0f}s)",
                  flush=True)
    rec = dict(script="r2_darcy.py", args=vars(args), final_test_rel_l2=hist[-1][2],
               final_train_rel_l2=hist[-1][1], history=hist,
               n_params=int(sum(p.numel() for p in model.parameters())),
               published=dict(s85=0.0108, s141=0.0109), minutes=(time.time() - t0) / 60)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(f"FINAL s={args.s} padding={args.padding}: test rel L2 = {hist[-1][2]:.4%} "
          f"(published FNO {rec['published'].get('s'+str(args.s), float('nan')):.2%})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", type=int, default=1100); g.add_argument("--seed0", type=int, default=20210)
    g.add_argument("--workers", type=int, default=8); g.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True); t.add_argument("--s", type=int, default=85)
    t.add_argument("--padding", type=int, default=9); t.add_argument("--modes", type=int, default=12)
    t.add_argument("--width", type=int, default=32); t.add_argument("--epochs", type=int, default=500)
    t.add_argument("--ntrain", type=int, default=1000); t.add_argument("--ntest", type=int, default=100)
    t.add_argument("--seed", type=int, default=0); t.add_argument("--out", required=True)
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else train(a)


if __name__ == "__main__":
    main()
