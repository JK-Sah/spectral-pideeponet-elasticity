#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_nonlinear_classical.py

Second-round (R2) classical studies on the finite-strain benchmark, referee
comment 4.  Run on one exclusive allocation with four threads, the timing
protocol of the paper (5 warm-up solves, median of the timed solves).

  1. POD rank sweep: POD-Galerkin at r = 4 ... 128 from the same 1,590
     training snapshots (seed-111 split of nonlinear_train_v2.py), error and
     convergence on the 397 validation and 397 test cases, per-case test errors
     (for the paired comparison with the learned operators), Newton iterations
     and single-query cost per rank.
  2. Load increments: Newton-FEM, POD-Galerkin (r = 32) and POD-DEIM
     (r = 32, m = 256) started with 1, 2, 3 or 6 increments, doubling on
     failure (n0, 2 n0, 4 n0, ..., then 24); fraction converging without a
     restart, iterations, difference to the stored reference, and cost.

    python r2_nonlinear_classical.py --data data_nonlinear/nonlinear.npz --out r.json
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np

from nonlinear_fem_fast import FastNonlinearFEM
from pod_deim import collect_trajectory_forces, reduced_galerkin_solve
from pod_deim_v2 import build_rom_v2, reduced_deim_solve_v2

FEM_TOL, FEM_MAXIT = 1e-9, 50
ROM_TOL, ROM_MAXIT = 1e-8, 60
MAX_STEPS = 24


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-300))


def adaptive(solve_once, n0):
    """Start with n0 increments and double on failure up to MAX_STEPS.
    Returns (u, info, n_used, restarts) or (None, info, None, restarts)."""
    seq, n = [], n0
    while n < MAX_STEPS:
        seq.append(n); n *= 2
    seq.append(MAX_STEPS)                           # always end with the finest schedule
    info = {}
    for restarts, n in enumerate(seq):
        try:
            u, info = solve_once(n)
        except Exception as e:                      # singular tangent
            u, info = None, dict(converged=False, error=type(e).__name__)
        if u is not None and info.get("converged", True) and np.all(np.isfinite(u)):
            return u, info, n, restarts
    return None, info, None, len(seq)


def iters(info):
    return int(info.get("newton_iters", info.get("newton", 0)))


def sweep(solver, cases, f, u_ref, n0):
    errs, its, used, first_try = [], [], [], 0
    for i in cases:
        u, info, n, rs = adaptive(lambda n: solver(f[i].astype(np.float64), n), n0)
        if u is None:
            errs.append(None); continue
        errs.append(rel(u, u_ref[i].astype(np.float64)))
        its.append(iters(info)); used.append(n); first_try += (rs == 0)
    ok = [e for e in errs if e is not None]
    return dict(n_cases=len(cases), n_converged=len(ok), n_diverged=len(cases) - len(ok),
                converged_without_restart=int(first_try),
                err_mean=float(np.mean(ok)) if ok else None,
                err_std=float(np.std(ok)) if ok else None,
                newton_iters_mean=float(np.mean(its)) if its else None,
                increments_used={str(k): used.count(k) for k in sorted(set(used))},
                per_case=errs)


def timed(fn, inputs, warm=5, reps=50):
    for i in range(warm):
        fn(inputs[i % len(inputs)])
    ts = []
    for i in range(reps):
        t0 = time.perf_counter(); fn(inputs[i % len(inputs)]); ts.append(1e3 * (time.perf_counter() - t0))
    return dict(median_ms=float(np.median(ts)), q25=float(np.percentile(ts, 25)),
                q75=float(np.percentile(ts, 75)), reps=reps, warm=warm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 24, 32, 48, 64, 96, 128])
    ap.add_argument("--increments", type=int, nargs="+", default=[1, 2, 3, 6])
    ap.add_argument("--sweep_n0", type=int, nargs="+", default=[6],
                    help="starting increment counts for the rank sweep")
    ap.add_argument("--skip_increments", action="store_true")
    ap.add_argument("--r_inc", type=int, default=32)
    ap.add_argument("--m_deim", type=int, default=256)
    ap.add_argument("--n_traj", type=int, default=40)
    ap.add_argument("--split_seed", type=int, default=111)
    ap.add_argument("--val_frac", type=float, default=0.20)
    ap.add_argument("--n_eval", type=int, default=0, help="limit val/test cases (smoke tests)")
    ap.add_argument("--n_time", type=int, default=50, help="test cases cycled through for timing")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    z = np.load(a.data)
    f_all, u_all, f_te, u_te = z["f_tr"], z["u_tr"], z["f_te"], z["u_te"]
    perm = np.random.default_rng(a.split_seed).permutation(f_all.shape[0])
    n_val = int(round(a.val_frac * f_all.shape[0]))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    val_cases = val_idx[:a.n_eval] if a.n_eval else val_idx
    test_cases = np.arange(a.n_eval or f_te.shape[0])
    fem = FastNonlinearFEM(f_all.shape[1]); free = fem.free
    out = dict(script="r2_nonlinear_classical.py", args=vars(a),
               threads=dict(omp=os.environ.get("OMP_NUM_THREADS"),
                            openblas=os.environ.get("OPENBLAS_NUM_THREADS"),
                            mkl=os.environ.get("MKL_NUM_THREADS")),
               split=dict(seed=a.split_seed, n_train=int(len(tr_idx)), n_val=int(len(val_idx)),
                          n_val_evaluated=int(len(val_cases)), n_test=int(len(test_cases))),
               mesh=dict(res=int(fem.res), n_elem=int(fem.n_elem), n_free=int(free.size)))
    tcases = [f_te[i].astype(np.float64) for i in test_cases[:a.n_time]]

    # ---- POD basis from the training snapshots --------------------------------
    t0 = time.perf_counter()
    S = np.asarray(u_all[tr_idx].reshape(len(tr_idx), -1)[:, free], dtype=np.float64)
    U, sv, _ = np.linalg.svd(S.T, full_matrices=False)
    out["pod"] = dict(n_snapshots=int(S.shape[0]), svd_s=time.perf_counter() - t0,
                      energy=(np.cumsum(sv ** 2) / np.sum(sv ** 2))[:max(a.ranks)].tolist())
    print(f"[pod] {S.shape[0]} snapshots x {S.shape[1]} free dofs, SVD {out['pod']['svd_s']:.2f} s", flush=True)

    # ---- 1. rank sweep (6 increments, as in R1) --------------------------------
    out["rank_sweep_by_n0"] = {}
    for n0 in a.sweep_n0:
        rows = []
        for r in a.ranks:
            V = U[:, :r].copy()
            gal = lambda f, n, V=V: reduced_galerkin_solve(fem, f, V, n_steps=n, tol=ROM_TOL, maxit=ROM_MAXIT)
            va = sweep(gal, val_cases, f_all, u_all, n0)
            te = sweep(gal, test_cases, f_te, u_te, n0)
            conv = [f for f in tcases if adaptive(lambda n, f=f: gal(f, n), n0)[0] is not None]
            tm = timed(lambda f: adaptive(lambda n: gal(f, n), n0), conv or tcases, reps=a.reps)
            rows.append(dict(r=r, n0=n0, val={k: v for k, v in va.items() if k != "per_case"}, test=te, time=tm))
            print(f"[rank r={r:3d} n0={n0}] val {va['err_mean']} ({va['n_diverged']} div)  test {te['err_mean']} "
                  f"({te['n_diverged']} div, {te['converged_without_restart']} no-restart)  "
                  f"{tm['median_ms']:.1f} ms  ({(time.time()-t_start)/60:.1f} min)", flush=True)
        out["rank_sweep_by_n0"][str(n0)] = rows
    out["rank_sweep"] = out["rank_sweep_by_n0"][str(a.sweep_n0[0])]
    if a.skip_increments:
        out["minutes"] = (time.time() - t_start) / 60
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1)); print("wrote", a.out, "R2_NLCLASSICAL_DONE")
        return

    # ---- 2. load increments ----------------------------------------------------
    V = U[:, :a.r_inc].copy()
    Fs = collect_trajectory_forces(fem, V, [f_all[i].astype(np.float64) for i in tr_idx[:a.n_traj]],
                                   n_steps=6)
    rom = build_rom_v2(fem, S, a.r_inc, a.m_deim, Fs)
    solvers = {
        "newton_fem": lambda f, n: fem.solve(f, n_steps=n, tol=FEM_TOL, maxit=FEM_MAXIT),
        f"pod_galerkin_r{a.r_inc}": lambda f, n: reduced_galerkin_solve(fem, f, V, n_steps=n,
                                                                       tol=ROM_TOL, maxit=ROM_MAXIT),
        f"pod_deim_r{a.r_inc}_m{a.m_deim}": lambda f, n: reduced_deim_solve_v2(fem, f, rom, n_steps=n),
    }
    inc = {}
    for name, sol in solvers.items():
        inc[name] = {}
        for n0 in a.increments:
            te = sweep(sol, test_cases, f_te, u_te, n0)
            conv = [f for f in tcases if adaptive(lambda n, f=f: sol(f, n), n0)[0] is not None]
            tm = timed(lambda f: adaptive(lambda n: sol(f, n), n0), conv or tcases, reps=a.reps)
            inc[name][str(n0)] = dict(test=te, time=tm)
            print(f"[inc {name} n0={n0}] err {te['err_mean']}  no-restart {te['converged_without_restart']}"
                  f"/{te['n_cases']}  div {te['n_diverged']}  newton {te['newton_iters_mean']}  "
                  f"{tm['median_ms']:.1f} ms  ({(time.time()-t_start)/60:.1f} min)", flush=True)
    out["load_increments"] = inc
    out["minutes"] = (time.time() - t_start) / 60
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out, "R2_NLCLASSICAL_DONE")


if __name__ == "__main__":
    main()
