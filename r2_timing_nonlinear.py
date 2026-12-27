#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_timing_nonlinear.py

Single-query cost of every method on the finite-strain benchmark in one job
(referee comments 4 and 5): Newton-FEM, POD-Galerkin over the rank sweep and
POD-DEIM, each started from n0 load increments with the restart chain of
r2_nonlinear_classical.py (n0, 2 n0, ... then 24), and the learned operators
from their checkpoints.  Every method receives the body-force field on the
29 x 29 grid and returns the displacement field on that grid.  Accuracies of
the classical methods are those of r2_nonlinear_classical.py on the same 397
test cases; the learned ones are recomputed here from the checkpoints.

Software: Newton-FEM and the reduced models -- NumPy/SciPy (SuperLU for the
sparse tangent, LAPACK for the reduced systems); learned models -- PyTorch,
CPU, float32, denormals flushed.

Protocol: one exclusive allocation, --threads for every library; classical
methods 5 warm-up solves and the median of 50 over the first test cases that
converge; learned models 10 warm-ups and the median of 100 single queries,
and the median of 10 batches of 128.

    python r2_timing_nonlinear.py --data data_nonlinear/nonlinear.npz --ckpts ck.json --out t.json
"""
import argparse, json, os, platform, time
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", default="", help="json {name: checkpoint path} of r2_nonlinear.py runs")
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 48, 64, 96, 128])
    ap.add_argument("--n0", type=int, nargs="+", default=[2, 3, 6])
    ap.add_argument("--r_deim", type=int, default=32)
    ap.add_argument("--m_deim", type=int, default=256)
    ap.add_argument("--n_traj", type=int, default=40)
    ap.add_argument("--split_seed", type=int, default=111)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n_time", type=int, default=50)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    import scipy, torch
    torch.set_num_threads(a.threads); torch.set_flush_denormal(True)
    import cmame_extended_study as st
    from cmame_extended_study import PhysicsConfig, build_modes
    from nonlinear_fem_fast import FastNonlinearFEM
    from pod_deim import collect_trajectory_forces, reduced_galerkin_solve
    from pod_deim_v2 import build_rom_v2, reduced_deim_solve_v2
    import r2_common as rc
    import r2_nonlinear_classical as nc

    z = np.load(a.data)
    f_all, u_all, f_te, u_te = z["f_tr"], z["u_tr"], z["f_te"], z["u_te"]
    perm = np.random.default_rng(a.split_seed).permutation(f_all.shape[0])
    tr_idx = perm[int(round(0.2 * f_all.shape[0])):]
    fem = FastNonlinearFEM(f_all.shape[1]); free = fem.free
    tcases = [f_te[i].astype(np.float64) for i in range(a.n_time)]
    out = dict(protocol=dict(threads=a.threads, convention="force field in, displacement field out",
                             classical=f"5 warm-up, median of {a.reps} over the first {a.n_time} test cases "
                                       "that converge, restarts included",
                             torch_single="10 warm-up, median of 100",
                             torch_batched="batch 128, 3 warm-up, median of 10", flush_denormal=True),
               software=dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, torch=torch.__version__,
                             cpu=platform.processor() or platform.machine()))

    def time_solver(sol, n0):
        conv = [f for f in tcases if nc.adaptive(lambda n, f=f: sol(f, n), n0)[0] is not None]
        t = nc.timed(lambda f: nc.adaptive(lambda n: sol(f, n), n0), conv or tcases, reps=a.reps)
        return dict(t, n_timed_cases=len(conv))

    S = np.asarray(u_all[tr_idx].reshape(len(tr_idx), -1)[:, free], dtype=np.float64)
    U, _, _ = np.linalg.svd(S.T, full_matrices=False)
    classical = {}
    newton = lambda f, n: fem.solve(f, n_steps=n, tol=nc.FEM_TOL, maxit=nc.FEM_MAXIT)
    for n0 in a.n0:
        classical[f"newton_fem|n0={n0}"] = time_solver(newton, n0)
        print(f"[newton n0={n0}] {classical[f'newton_fem|n0={n0}']['median_ms']:.1f} ms", flush=True)
    for r in a.ranks:
        V = U[:, :r].copy()
        gal = lambda f, n, V=V: reduced_galerkin_solve(fem, f, V, n_steps=n, tol=nc.ROM_TOL, maxit=nc.ROM_MAXIT)
        for n0 in a.n0:
            classical[f"pod_galerkin_r{r}|n0={n0}"] = time_solver(gal, n0)
            print(f"[pod-g r={r} n0={n0}] {classical[f'pod_galerkin_r{r}|n0={n0}']['median_ms']:.1f} ms", flush=True)
    V = U[:, :a.r_deim].copy()
    Fs = collect_trajectory_forces(fem, V, [f_all[i].astype(np.float64) for i in tr_idx[:a.n_traj]], n_steps=6)
    rom = build_rom_v2(fem, S, a.r_deim, a.m_deim, Fs)
    deim = lambda f, n: reduced_deim_solve_v2(fem, f, rom, n_steps=n)
    for n0 in a.n0:
        k = f"pod_deim_r{a.r_deim}_m{a.m_deim}|n0={n0}"
        classical[k] = time_solver(deim, n0)
        print(f"[deim n0={n0}] {classical[k]['median_ms']:.1f} ms", flush=True)
    out["classical"] = classical

    t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    fT, uT = t(f_te), t(u_te)
    learned = {}
    for name, path in (json.loads(Path(a.ckpts).read_text()).items() if a.ckpts else []):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ar = argparse.Namespace(**ck["args"])
        ftr, utr = t(f_all[tr_idx]), t(u_all[tr_idx])        # shapes only; buffers come from the checkpoint
        if ar.model == "fno":
            m = rc.NormFNO(ftr, utr, modes=ar.fno_modes, width=ar.fno_width, n_layers=4, padding=ar.fno_padding)
        else:
            m = rc.NormSpectral(build_modes(ar.trunk), PhysicsConfig(res=ftr.shape[1], nu=0.30), ftr, utr,
                                ar.hidden, ar.depth, norm=getattr(ar, "norm", "feature"))
        m.load_state_dict(ck["state_dict"]); m.eval()
        fast, diff = rc.for_inference(m, fT[:8])
        one = [fT[i:i + 1] for i in range(50)]
        with torch.no_grad():
            s1 = nc.timed(lambda x: fast(x), one, warm=10, reps=100)["median_ms"]
            sb = nc.timed(lambda x: fast(x), [fT[:128]], warm=3, reps=10)["median_ms"] / 128
            ref = None if fast is m else dict(          # the layout of the reference implementation, for comparison
                single=nc.timed(lambda x: m(x), one, warm=10, reps=100)["median_ms"],
                batched=nc.timed(lambda x: m(x), [fT[:128]], warm=3, reps=10)["median_ms"] / 128)
            up = torch.cat([m(fT[i:i + 100]) for i in range(0, len(fT), 100)])
        err = float(((up - uT).flatten(1).norm(dim=1) / uT.flatten(1).norm(dim=1)).mean())
        learned[name] = dict(checkpoint=str(path), single_query_ms=s1, batched_ms_per_sample=sb, rel_err=err,
                             reference_layout=ref, n_params=int(sum(p.numel() for p in m.parameters())),
                             subnormal_fraction=rc.subnormal_fraction(m))
        print(f"[{name}] err {err:.4f}  single {s1:.3f} ms  batched {sb:.4f} ms/sample", flush=True)
    out["learned"] = learned
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out, "R2_TIMING_NL_DONE")


if __name__ == "__main__":
    main()
