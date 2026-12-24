#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_eval_linear.py

Noise robustness, out-of-distribution forcing and the field snapshots of the
displacement and stress figures, evaluated from saved R2 checkpoints of the
manufactured benchmark (r2_linear.py), with the protocol of R1's
eval_canonical_extras.py:

  noise: f + sigma * std(f) * eta, eta ~ N(0, I) with a fixed seed,
         sigma in {0, 0.01, 0.02, 0.05, 0.10, 0.20}
  OOD:   test sets drawn with K in {16, 20, 24, 28, 32} sine modes (seed 999)

The closed-form read-out is always included (it needs no checkpoint).

    python r2_eval_linear.py --ckpts sel.json --out extras.json
    sel.json: {"plain": [ckpt_s42, ckpt_s43, ckpt_s44], "fno": [...], ...}
"""
import argparse, json
from pathlib import Path
import numpy as np
import torch

from cmame_extended_study import PhysicsConfig, build_modes, make_dataset
import r2_common as rc
import r2_linear as rl

SIGMAS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
KS = [16, 20, 24, 28, 32]


def rel(p, u):
    return float(((p - u).flatten(1).norm(dim=1) / u.flatten(1).norm(dim=1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--snapshot_index", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    phys = PhysicsConfig()
    tr, va, (f_te, u_te) = rl.load_data(phys)
    g = torch.Generator().manual_seed(0)
    eta = torch.randn(f_te.shape, generator=g)
    f_std = f_te.std().item()
    rl_d = rl.DATA
    ood = {K: make_dataset(1, rl_d["n_test"], K, rl_d["coeff_scale"], phys,
                           seed_train=1, seed_test=rl_d["seed_test"]) for K in KS}

    def score(m):
        nz = [rel(rc.predict(m, f_te + s * f_std * eta, "cpu"), u_te) for s in SIGMAS]
        oo = [rel(rc.predict(m, ood[K]["test_f"], "cpu"), ood[K]["test_u"]) for K in KS]
        return nz, oo

    models = {"closed_form": [None]}
    models.update(json.loads(Path(a.ckpts).read_text()))
    res = dict(noise_sigmas=SIGMAS, ood_K=KS, noise={}, ood={}, checkpoints=models)
    snap = {"u_true": u_te[a.snapshot_index].numpy(), "f": f_te[a.snapshot_index].numpy()}
    for tag, paths in models.items():
        nz, oo = [], []
        for path in paths:
            if path is None:
                m = rc.NormAnchored(build_modes(16), phys, tr[0], tr[1])
            else:
                ck = torch.load(path, map_location="cpu", weights_only=False)
                args = argparse.Namespace(**ck["args"])
                m = rl.build(args, phys, build_modes(args.trunk), tr)
                m.load_state_dict(ck["state_dict"])
            m.eval()
            n_, o_ = score(m); nz.append(n_); oo.append(o_)
            if path is paths[0]:
                snap[f"u_pred_{tag}"] = rc.predict(m, f_te[a.snapshot_index:a.snapshot_index + 1], "cpu")[0].numpy()
        nz, oo = np.array(nz), np.array(oo)
        res["noise"][tag] = dict(mean=nz.mean(0).tolist(), std=nz.std(0).tolist(), per_seed=nz.tolist())
        res["ood"][tag] = dict(mean=oo.mean(0).tolist(), std=oo.std(0).tolist(), per_seed=oo.tolist())
        print(f"[{tag}] noise {np.round(nz.mean(0), 4).tolist()}  ood {np.round(oo.mean(0), 4).tolist()}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    np.savez_compressed(Path(a.out).with_suffix(".snapshot.npz"), **snap)
    print("R2_EXTRAS_DONE")


if __name__ == "__main__":
    main()
