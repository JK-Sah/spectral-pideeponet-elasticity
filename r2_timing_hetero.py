#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_timing_hetero.py

Per-query cost and accuracy of every method on a heterogeneous modulus-field
benchmark (smooth or rough), under one input/output convention (referee
comment 5): every method receives the body force and the nodal modulus field
on the 29 x 29 grid and returns the displacement field on that grid.

  finite elements   nodal-to-element modulus, assembly of the free-free
                    stiffness from precomputed index arrays, sparse LU
                    (SciPy SuperLU), solve, scatter to the grid
  POD-Galerkin      nodal-to-element modulus, the same assembly, projection
                    V^T K V, load vector and V^T b, dense LU of the r x r
                    system (LAPACK), V c, scatter to the grid
  learned           model(f, E) from its checkpoint (PyTorch, float32, CPU,
                    denormals flushed)

R1 timed the finite-element and reduced solves from a precomputed element
modulus and load vector and stopped at the free degrees of freedom; the
difference is recorded here as "core" timings next to the field-to-field ones.
R1 also extracted the free-free block from the full matrix on every query;
the assembly here builds it directly, which is how a many-query code would do
it, and the result is checked against R1's path.

The finite-element cost on 15-, 29- and 57-node meshes is timed with the
modulus sampled at that mesh's nodes (the cost does not depend on its values);
the accuracies of those meshes against the refined reference come from
hetero_fem_refine.py.  Reduced-order accuracy is computed here on every test
case, per rank.

Protocol: one exclusive allocation, --threads for every library; 5 warm-up
calls and the median of 50 for every method, single queries; learned models
also batched (128), 3 warm-ups and the median of 10.

    python r2_timing_hetero.py --data data/hetero_field.npz --ckpts ck.json --out t.json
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
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpts", default="", help="json {name: checkpoint path} of r2_hetero.py runs")
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64, 128, 256, 384, 512])
    ap.add_argument("--meshes", type=int, nargs="+", default=[15, 29, 57])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--n_err", type=int, default=0, help="test cases scored for ROM accuracy (0 = all)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = str(a.threads)
    import scipy, torch
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from scipy.linalg import lu_factor, lu_solve
    torch.set_num_threads(a.threads); torch.set_flush_denormal(True)
    from hetero_field import HeteroFieldQ4, nodal_to_elem
    from cmame_extended_study import PhysicsConfig
    import r2_common as rc, r2_hetero as rh

    (f_tr, E_tr, u_tr), _, (f_te, E_te, u_te) = rh.load_split(a.data)
    fN, EN, uN = (x.numpy().astype(np.float64) for x in (f_te, E_te, u_te))
    res = fN.shape[1]
    out = dict(protocol=dict(threads=a.threads, convention="force and nodal modulus fields in, "
                             "displacement field out", single="5 warm-up, median of 50",
                             batched=f"batch {a.batch}, 3 warm-up, median of 10", flush_denormal=True),
               data=a.data, n_test=int(len(fN)),
               software=dict(python=platform.python_version(), numpy=np.__version__,
                             scipy=scipy.__version__, torch=torch.__version__,
                             cpu=platform.processor() or platform.machine()))

    class FreeQ4:
        """Free-free stiffness assembled directly from precomputed index arrays."""
        def __init__(s, res):
            s.hf = HeteroFieldQ4(res, nu=0.30); hf = s.hf
            pos = -np.ones(hf.n_dof, dtype=np.int64)
            pos[hf.free] = np.arange(hf.free.size)
            r_, c_ = pos[hf.rows], pos[hf.cols]
            keep = (r_ >= 0) & (c_ >= 0)
            s.r, s.c, s.n = r_[keep], c_[keep], hf.free.size
            s.base, s.elem = hf.base[keep], hf.elem[keep]
            s.res, s.free = res, hf.free

        def K(s, Ee):
            return sp.csc_matrix((s.base * Ee.reshape(-1)[s.elem], (s.r, s.c)), shape=(s.n, s.n))

        def b(s, f):
            return s.hf.rhs(f)[s.free]

        def scatter(s, uf):
            u = np.zeros(2 * s.res * s.res); u[s.free] = uf
            return u.reshape(s.res, s.res, 2)

        def solve(s, f, E):
            return s.scatter(spla.splu(s.K(nodal_to_elem(E))).solve(s.b(f)))

    # ---- finite elements ----------------------------------------------------
    q = FreeQ4(res)
    Ee0 = nodal_to_elem(EN[0])
    chk = np.abs(q.K(Ee0) - q.hf.assemble(Ee0)[np.ix_(q.free, q.free)]).max()
    u0 = q.solve(fN[0], EN[0])
    fem_err = float(np.mean([np.linalg.norm(q.solve(fN[i], EN[i]) - uN[i]) / np.linalg.norm(uN[i])
                             for i in range(len(fN))]))
    out["fem_check"] = dict(max_abs_diff_vs_R1_assembly=float(chk),
                            rel_err_case0_vs_R1_solve=float(np.linalg.norm(u0 - q.hf.solve(fN[0], Ee0)[0])
                                                            / np.linalg.norm(u0)))
    fem = []
    for nodes in a.meshes:
        qm = q if nodes == res else FreeQ4(nodes)
        xs = np.linspace(0, 1, nodes); src = np.linspace(0, 1, res)
        from scipy.interpolate import RegularGridInterpolator as RGI
        X, Y = np.meshgrid(xs, xs, indexing="ij"); pts = np.stack([X.ravel(), Y.ravel()], -1)
        Em = RGI((src, src), EN[0])(pts).reshape(nodes, nodes)
        fm = np.stack([RGI((src, src), fN[0][..., k])(pts).reshape(nodes, nodes) for k in (0, 1)], -1)
        t = timed(lambda: qm.solve(fm, Em), 5, 50)
        row = dict(nodes=nodes, elements=f"{nodes-1}x{nodes-1}", field_to_field_ms=t["median_ms"])
        if nodes == res:
            row["core_ms_R1_convention"] = timed(lambda: q.hf.solve(fN[0], Ee0), 5, 50)["median_ms"]
            row["rel_err_vs_reference"] = fem_err
        fem.append(row)
        print(f"[fem {nodes-1}x{nodes-1}] {t['median_ms']:.3f} ms" +
              (f"  (R1 path {row['core_ms_R1_convention']:.3f} ms)  err {fem_err:.4f}" if nodes == res else ""),
              flush=True)
    out["fem"] = fem

    # ---- POD-Galerkin -------------------------------------------------------
    S = u_tr.numpy().astype(np.float64).reshape(u_tr.shape[0], -1)[:, q.free]
    t0 = time.perf_counter(); U, sv, _ = np.linalg.svd(S.T, full_matrices=False); svd_s = time.perf_counter() - t0
    out["pod"] = dict(n_snapshots=int(S.shape[0]), svd_s=svd_s,
                      energy=(np.cumsum(sv ** 2) / np.sum(sv ** 2)).tolist())
    n_err = a.n_err or len(fN)
    rom = []
    for r in a.ranks:
        if r > U.shape[1]:
            continue
        V = np.ascontiguousarray(U[:, :r])

        def query(f, E, V=V):
            K = q.K(nodal_to_elem(E))
            c = lu_solve(lu_factor(V.T @ (K @ V)), V.T @ q.b(f))
            return q.scatter(V @ c)

        Ee, b0 = nodal_to_elem(EN[0]), q.b(fN[0])

        def core(V=V):                    # R1's convention: element modulus and load vector given
            K = q.K(Ee)
            return V @ lu_solve(lu_factor(V.T @ (K @ V)), V.T @ b0)

        err = float(np.mean([np.linalg.norm(query(fN[i], EN[i]) - uN[i]) / np.linalg.norm(uN[i])
                             for i in range(n_err)]))
        proj = float(np.mean([np.linalg.norm(V @ (V.T @ uN[i].reshape(-1)[q.free]) - uN[i].reshape(-1)[q.free])
                              / np.linalg.norm(uN[i]) for i in range(n_err)]))
        t = timed(lambda: query(fN[0], EN[0]), 5, 50)
        tc = timed(core, 5, 50)
        rom.append(dict(rank=r, rel_err=err, projection_floor=proj, field_to_field_ms=t["median_ms"],
                        core_ms_R1_convention=tc["median_ms"], storage_MB=V.nbytes / 2**20))
        print(f"[rom r={r:3d}] err {err:.4f} (floor {proj:.4f})  {t['median_ms']:.3f} ms "
              f"(core {tc['median_ms']:.3f} ms)", flush=True)
    out["rom"] = rom

    # ---- learned operators ---------------------------------------------------
    phys = PhysicsConfig(res=res)
    learned = {}
    for name, path in (json.loads(Path(a.ckpts).read_text()).items() if a.ckpts else []):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        args = argparse.Namespace(**ck["args"])
        m = rh.build(args, phys, f_tr, E_tr, u_tr); m.load_state_dict(ck["state_dict"]); m.eval()
        nb = min(a.batch, f_te.shape[0])
        fast, diff = rc.for_inference(m, f_te[:8], E_te[:8])
        with torch.no_grad():
            s1 = timed(lambda: fast(f_te[:1], E_te[:1]), 5, 50)["median_ms"]
            sb = timed(lambda: fast(f_te[:nb], E_te[:nb]), 3, 10)["median_ms"] / nb
            ref = None if fast is m else dict(          # the layout of the reference implementation, for comparison
                single=timed(lambda: m(f_te[:1], E_te[:1]), 5, 50)["median_ms"],
                batched=timed(lambda: m(f_te[:nb], E_te[:nb]), 3, 10)["median_ms"] / nb)
            up = torch.cat([m(f_te[i:i + 100], E_te[i:i + 100]) for i in range(0, len(f_te), 100)])
        err = float(((up - u_te).flatten(1).norm(dim=1) / u_te.flatten(1).norm(dim=1)).mean())
        learned[name] = dict(checkpoint=str(path), single_query_ms=s1, batched_ms_per_sample=sb,
                             reference_layout=ref, rel_err=err, n_params=int(sum(p.numel() for p in m.parameters())),
                             storage_MB=sum(p.numel() * p.element_size() for p in m.state_dict().values()) / 2**20,
                             subnormal_fraction=rc.subnormal_fraction(m))
        print(f"[{name}] err {err:.4f}  single {s1:.3f} ms  batched {sb:.4f} ms/sample", flush=True)
    out["learned"] = learned
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out, "R2_TIMING_HETERO_DONE")


if __name__ == "__main__":
    main()
