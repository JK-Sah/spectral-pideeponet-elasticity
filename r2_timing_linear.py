#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_timing_linear.py

Per-query cost of every method on the manufactured (fixed-operator) benchmark
under one input/output convention (referee comment 5): every method receives
the body-force field on the 29 x 29 grid and returns the displacement field on
that grid.  The R1 reduced-order figure started from a pre-assembled load
vector and stopped at the reduced coefficients; here it assembles the load
vector from the field and writes the displacement back to the grid, as the
finite-element solve always did.  The closed-form read-out is timed in NumPy
and in PyTorch, to separate the cost of the arithmetic from the framework.

Software stack (recorded in the output): finite elements -- SciPy sparse LU
(SuperLU); reduced-order model -- NumPy/SciPy dense LAPACK; closed form --
NumPy and PyTorch; learned models -- PyTorch, CPU, float32, denormals flushed.

Protocol: one exclusive allocation, --threads for every library; classical
methods and the NumPy closed form 5 warm-up calls and the median of 50; PyTorch
models 10 warm-ups and the median of 100 single queries, and the median of 10
batches of 128 for throughput.

    python r2_timing_linear.py --ckpts ckpts.json --threads 4 --out timing.json
"""
import argparse, json, os, platform, time
from pathlib import Path
import numpy as np


def timed(fn, warm, reps):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    a = np.array(ts)
    return dict(median_ms=float(np.median(a)), q25=float(np.percentile(a, 25)),
                q75=float(np.percentile(a, 75)), reps=reps, warm=warm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="", help="json {name: checkpoint path} of r2_linear.py runs")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--meshes", type=int, nargs="+", default=[15, 29, 57, 113])
    ap.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    import scipy, torch
    from scipy.linalg import lu_factor, lu_solve
    torch.set_num_threads(a.threads); torch.set_flush_denormal(True)
    import cmame_extended_study as st
    from cmame_extended_study import PhysicsConfig, make_dataset, build_modes
    from revision_new_benchmarks import FemSolver
    from rom_baseline import assemble_K_free
    from hetero_field import HeteroFieldQ4
    import r2_common as rc, r2_linear as rl

    phys = PhysicsConfig(); lam, mu = phys.lame
    tr, va, te = rl.load_data(phys)
    f_np = te[0].numpy().astype(np.float64)
    out = dict(protocol=dict(threads=a.threads, convention="force field in, displacement field out",
                             classical="5 warm-up, median of 50", torch_single="10 warm-up, median of 100",
                             torch_batched="batch 128, 3 warm-up, median of 10", flush_denormal=True),
               software=dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, torch=torch.__version__,
                             cpu=platform.processor() or platform.machine()))
    try:
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.show_config()
        out["software"]["numpy_blas"] = buf.getvalue()[-1500:]
    except Exception:
        pass

    # ---- finite elements: factorization reuse, mesh sweep -------------------
    def forcing_at(res):
        ph = PhysicsConfig(res=res)
        d = make_dataset(3000, 1, 16, 0.04, ph, seed_train=42, seed_test=999)
        return d["test_f"].numpy()[0].astype(np.float64)

    fem = []
    for res in a.meshes:
        fg = forcing_at(res)
        t0 = time.perf_counter(); sol = FemSolver(res, lam, mu); setup = (time.perf_counter() - t0) * 1e3
        so = timed(lambda: sol.solve(fg), 5, 50)
        hf = HeteroFieldQ4(res, nu=phys.nu); E1 = np.ones((res - 1, res - 1))
        pq = timed(lambda: hf.solve(fg, E1), 5, 50)
        fem.append(dict(res=res, setup_ms=setup, solve_ms=so["median_ms"],
                        amortized_ms=setup / a.n_test + so["median_ms"], per_query_ms=pq["median_ms"]))
        print(f"[fem {res-1}x{res-1}] solve {so['median_ms']:.3f}  amortized "
              f"{fem[-1]['amortized_ms']:.3f}  per-query {pq['median_ms']:.3f} ms", flush=True)
    out["fem"] = fem

    # ---- reduced-order model, field in / field out ---------------------------
    res = phys.res
    sol = FemSolver(res, lam, mu)
    K_free, free = assemble_K_free(res, lam, mu)
    f_trn = tr[0][:200].numpy().astype(np.float64)        # basis from training forcings, as in R1
    snaps = np.array([sol.solve(f)[0].reshape(-1)[free] for f in f_trn])
    U, _, _ = np.linalg.svd(snaps.T, full_matrices=False)
    fg = f_np[0]
    rom = []
    for r in a.ranks:
        if r > U.shape[1]:
            continue
        V = U[:, :r]; luf = lu_factor(V.T @ (K_free @ V))
        def query(f=fg, V=V, luf=luf):
            b = sol.rhs(f)[free]
            u = np.zeros(2 * res * res); u[free] = V @ lu_solve(luf, V.T @ b)
            return u.reshape(res, res, 2)
        core = timed(lambda V=V, luf=luf, b=sol.rhs(fg)[free]: V @ lu_solve(luf, V.T @ b), 5, 50)
        full = timed(query, 5, 50)
        u_np = te[1].numpy()
        err = float(np.mean([np.linalg.norm(query(f_np[i]) - u_np[i]) / np.linalg.norm(u_np[i])
                             for i in range(len(f_np))]))
        rom.append(dict(rank=r, rel_err=err, field_to_field_ms=full["median_ms"],
                        reduced_solve_only_ms=core["median_ms"], storage_MB=V.nbytes / 2**20))
        print(f"[rom r={r}] err {err:.4f}  field->field {full['median_ms']:.4f} ms  (reduced solve only "
              f"{core['median_ms']:.4f} ms)", flush=True)
    out["rom"] = rom

    # ---- closed form: NumPy and PyTorch --------------------------------------
    modes = build_modes(16); grid = st.make_grid(res)
    cf = rc.NormAnchored(modes, phys, tr[0], tr[1])          # epoch 0 = closed form
    W = cf.lin.weight.detach().double().numpy(); b0 = cf.lin.bias.detach().double().numpy()
    P = cf.proj.P.double().numpy(); phi = cf.phi.reshape(-1, len(modes)).double().numpy()
    M = len(modes)

    def cf_numpy(f):
        c = W @ np.concatenate([f[..., 0].ravel() @ P, f[..., 1].ravel() @ P]) + b0
        return np.stack([(phi @ c[:M]).reshape(res, res), (phi @ c[M:]).reshape(res, res)], -1)

    def cf_numpy_batch(F):
        B = F.shape[0]
        feats = np.concatenate([F[..., 0].reshape(B, -1) @ P, F[..., 1].reshape(B, -1) @ P], 1)
        c = feats @ W.T + b0
        return np.stack([(c[:, :M] @ phi.T).reshape(B, res, res), (c[:, M:] @ phi.T).reshape(B, res, res)], -1)

    class CFTorch(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.proj = cf.proj; s.lin = cf.lin; s.phi = cf.phi
        def forward(s, f):
            c = s.lin(s.proj(f))
            return torch.stack([torch.einsum("nm,ijm->nij", c[:, :M], s.phi),
                                torch.einsum("nm,ijm->nij", c[:, M:], s.phi)], -1)

    err_np = float(np.linalg.norm(cf_numpy(f_np[0]) - te[1][0].numpy()) / np.linalg.norm(te[1][0].numpy()))
    out["closed_form"] = dict(
        numpy_single_ms=timed(lambda: cf_numpy(f_np[0]), 5, 50)["median_ms"],
        numpy_batched_ms_per_sample=timed(lambda: cf_numpy_batch(f_np[:128]), 3, 10)["median_ms"] / 128,
        numpy_check_rel_err_case0=err_np)
    ct = CFTorch().eval()
    f1, F = te[0][:1], te[0][:128]
    with torch.no_grad():
        out["closed_form"]["torch_single_ms"] = timed(lambda: ct(f1), 10, 100)["median_ms"]
        out["closed_form"]["torch_batched_ms_per_sample"] = timed(lambda: ct(F), 3, 10)["median_ms"] / 128
    print(f"[closed form] numpy {out['closed_form']['numpy_single_ms']:.4f} ms, torch "
          f"{out['closed_form']['torch_single_ms']:.4f} ms (single); check err {err_np:.1e}", flush=True)

    # ---- learned models from checkpoints --------------------------------------
    learned = {}
    for name, path in (json.loads(Path(a.ckpts).read_text()).items() if a.ckpts else []):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        args = argparse.Namespace(**ck["args"])
        m = rl.build(args, phys, build_modes(args.trunk), tr); m.load_state_dict(ck["state_dict"]); m.eval()
        fast, diff = rc.for_inference(m, F[:8])
        with torch.no_grad():
            s1 = timed(lambda: fast(f1), 10, 100)["median_ms"]
            sb = timed(lambda: fast(F), 3, 10)["median_ms"] / 128
            ref = None if fast is m else dict(          # the layout of the reference implementation, for comparison
                single=timed(lambda: m(f1), 10, 100)["median_ms"],
                batched=timed(lambda: m(F), 3, 10)["median_ms"] / 128)
        learned[name] = dict(checkpoint=str(path), single_query_ms=s1, batched_ms_per_sample=sb,
                             reference_layout=ref, n_params=int(sum(p.numel() for p in m.parameters())),
                             subnormal_fraction=rc.subnormal_fraction(m))
        print(f"[{name}] single {s1:.4f} ms  batched {sb:.5f} ms/sample", flush=True)
    out["learned"] = learned
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out, "R2_TIMING_DONE")


if __name__ == "__main__":
    main()
