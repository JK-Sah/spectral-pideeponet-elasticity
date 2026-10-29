#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_figures.py

The figures of the second revision, drawn from the R2 result files only
(results_revision/r2/summary.json, the timing and evaluation outputs in
results_revision/r2/timing/, and the finite-element mesh errors of
results_revision/ledger.json, which the retraining does not change).  Nothing
is typed in by hand; a missing input raises.

  Figure_11_pareto              fixed-operator benchmark, error vs single-query cost
  Figure_5_ablation_studies     residual weight (validation) and training-set size
  Figure_3/4 fields             displacement and stress of the selected spectral branch
  Figure_9_noise_robustness     error vs input noise
  Figure_10_ood_generalization  error vs forcing modes in the test set

Colours (validated for colour-vision deficiency on all pairs): POD-Galerkin
blue, closed form green, spectral DeepONet magenta, FNO yellow, finite elements
neutral ink.  Every point carries a direct label in ink.

    python r2_figures.py
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from cmame_extended_study import PhysicsConfig, fd_strain_stress

RES = Path("results_revision")
R2 = RES / "r2"
OUT = Path("../CompMech_submission_ready")
OUT.mkdir(parents=True, exist_ok=True)

C_ROM, C_CF, C_SPEC, C_FNO, INK = "#2a78d6", "#008300", "#e87ba4", "#eda100", "#3a3a38"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "font.family": "serif",
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
                     "lines.linewidth": 1.6, "lines.markersize": 6.5,
                     "savefig.bbox": "tight", "savefig.dpi": 300})

S = json.loads((R2 / "summary.json").read_text())
LIN = S["linear"]["selection"]


def lbl(ax, x, y, text, dx=5, dy=4, ha="left"):
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=7.2,
                color=INK, ha=ha)


def median_single(timing, prefix):
    v = [r["single_query_ms"] for k, r in timing["learned"].items() if k.split("|")[0] == prefix]
    if not v:
        raise KeyError(prefix)
    return float(np.median(v))


# ---------------------------------------------------------------- Fig. 11 (pareto)
def fig_pareto():
    T = json.loads((R2 / "timing" / "linear.json").read_text())
    fem_err = {r["res"]: r["err"] for r in json.loads((RES / "ledger.json").read_text())
               if r["bench"] == "A" and r["method"] == "fem"}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    fx = [r["amortized_ms"] for r in T["fem"]]; fy = [fem_err[r["res"]] for r in T["fem"]]
    ax.plot(fx, fy, "-o", color=INK, label="Q4 FEM, factorization reuse (mesh)")
    for x, y, r in zip(fx, fy, T["fem"]):
        first = r["res"] == T["fem"][0]["res"]
        lbl(ax, x, y, f"{r['res'] - 1}$\\times${r['res'] - 1}", dx=-7 if first else 2,
            dy=-3 if first else -12, ha="right" if first else "left")
    rom = [r for r in T["rom"]]
    ax.plot([r["field_to_field_ms"] for r in rom], [r["rel_err"] for r in rom], "-s", color=C_ROM,
            label="POD--Galerkin (rank $r$)")
    place = {8: (-6, -2, "right"), 16: (7, -1, "left"), 32: (-4, 6, "left"), 64: (-4, -11, "left"),
             128: (-2, 6, "left")}
    for r in rom:
        dx, dy, ha = place.get(r["rank"], (4, 4, "left"))
        lbl(ax, r["field_to_field_ms"], r["rel_err"], f"$r$={r['rank']}", dx=dx, dy=dy, ha=ha)
    cf = T["closed_form"]
    cf_err = S["linear"]["selection"]["anchored|field|M16"]["test_mean"]
    ax.plot([cf["numpy_single_ms"]], [cf_err], "*", ms=12, color=C_CF, label="Closed-form read-out (NumPy)")
    ax.plot([cf["torch_single_ms"]], [cf_err], "*", ms=12, mfc="white", mec=C_CF,
            label="Closed-form read-out (PyTorch)")
    lbl(ax, cf["numpy_single_ms"], cf_err, "NumPy", dx=0, dy=9, ha="center")
    lbl(ax, cf["torch_single_ms"], cf_err, "PyTorch", dx=0, dy=9, ha="center")
    for key, M in (("plain|field/none|M16", 16), ("plain|field/none|M64", 64)):
        x, y = median_single(T, f"plain_M{M}"), LIN[key]["test_mean"]
        ax.plot([x], [y], "D", color=C_SPEC, label="Spectral DeepONet" if M == 16 else None)
        lbl(ax, x, y, f"$M$={M}", dx=-7, dy=-8 if M == 16 else 1, ha="right")
    for prefix, key, mk, name in (("fno", "fno|rel|M16|wd32md12", "P", "FNO"),
                                  ("fno_matched", "fno|rel|M16|wd9md14", "X", "FNO, 14 modes, width 9")):
        x, y = median_single(T, prefix), LIN[key]["test_mean"]
        ax.plot([x], [y], mk, ms=8, color=C_FNO, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Single-query cost (ms)"); ax.set_ylabel(r"Displacement relative $L^2$ error")
    ax.set_title("Fixed-operator benchmark: error against single-query cost")
    ax.set_ylim(1e-7, 1.5)
    ax.legend(fontsize=6.8, loc="upper right", framealpha=0.95)
    fig.savefig(OUT / "Figure_11_pareto.pdf"); plt.close(fig)


# ---------------------------------------------------------------- Fig. 5 (ablation)
def fig_ablation():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    curves = (("plain|field/none|M16", "Spectral, no scaling", C_SPEC, "-D"),
              ("plain|field|M16", "Spectral, per-feature scaling", C_SPEC, "--d"),
              ("fno|rel|M16|wd32md12", "FNO", C_FNO, "-P"))
    for key, name, col, st in curves:
        vb = LIN[key]["val_by_w"]
        ws = sorted(float(w) for w in vb)
        x = [max(w, 3e-4) for w in ws]               # w = 0 drawn at the left edge
        a.plot(x, [100 * vb[str(w)] for w in ws], st, color=col, label=name,
               mfc="white" if st.startswith("--") else col)
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel(r"Residual weight $w_\mathrm{PDE}$ (leftmost point: 0)")
    a.set_ylabel("Validation displacement error (%)")
    a.set_title("(a) Error against residual weight, $M$=16")
    a.legend(fontsize=7, framealpha=0.95)
    NS = S["nsize"]["selection"]
    for scale, name, col, st in (("field/none", "Spectral, no scaling", C_SPEC, "-D"),
                                 ("field", "Spectral, per-feature scaling", C_SPEC, "--d")):
        pts = sorted((int(k.split("|")[0][1:]), v["test_mean"], v["test_std"]) for k, v in NS.items()
                     if k.split("|")[1] == "plain" and k.split("|")[2] == scale)
        full = LIN[f"plain|{scale}|M16"]
        pts.append((3000, full["test_mean"], full["test_std"]))
        n, m, sd = zip(*pts)
        b.errorbar(n, [100 * v for v in m], yerr=[100 * v for v in sd], fmt=st, color=col, label=name,
                   mfc="white" if st.startswith("--") else col, capsize=2)
    pts = sorted((int(k.split("|")[0][1:]), v["test_mean"], v["test_std"]) for k, v in NS.items()
                 if k.split("|")[1] == "fno")
    full = LIN["fno|rel|M16|wd32md12"]
    pts.append((3000, full["test_mean"], full["test_std"]))
    n, m, sd = zip(*pts)
    b.errorbar(n, [100 * v for v in m], yerr=[100 * v for v in sd], fmt="-P", color=C_FNO, label="FNO", capsize=2)
    b.set_xscale("log"); b.set_yscale("log")
    b.set_xlabel("Training pairs"); b.set_ylabel("Test displacement error (%)")
    b.set_title("(b) Error against training-set size, $M$=16")
    b.legend(fontsize=7, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "Figure_5_ablation_studies.pdf"); plt.close(fig)


# ---------------------------------------------------------------- Figs. 9, 10
def fig_noise_ood():
    ex = json.loads((R2 / "timing" / "linear_extras_v2.json").read_text())
    models = (("closed_form", "Closed-form read-out", C_CF, "-*"),
              ("plain_M16", "Spectral DeepONet, $M$=16", C_SPEC, "-D"),
              ("ood_M24", "Spectral DeepONet, $M$=24", C_SPEC, "--d"),
              ("fno", "FNO", C_FNO, "-P"),
              ("fno_matched", "FNO, 14 modes, width 9", C_FNO, "--X"))
    for key, fn, xs, xl, title in (
            ("noise", "Figure_9_noise_robustness.pdf", [100 * s for s in ex["noise_sigmas"]],
             "Input noise (% of the forcing's s.d.)", "Error against input noise"),
            ("ood", "Figure_10_ood_generalization.pdf", ex["ood_K"],
             "Forcing modes $K$ (trained on $K$=16)", "Error against forcing modes in the test set")):
        fig, ax = plt.subplots(figsize=(5.0, 3.4))
        for tag, name, col, st in models:
            if key == "noise" and tag == "ood_M24":
                continue
            m = 100 * np.array(ex[key][tag]["mean"])
            # log axes: drop the zero-noise point, and the closed form's in-distribution
            # point (exact to 4e-7, far below the other curves; stated in the caption)
            x, y = (xs[1:], m[1:]) if key == "noise" or tag == "closed_form" else (xs, m)
            ax.plot(x, y, st, color=col, label=name, mfc="white" if st.startswith("--") else col)
        if key == "ood":
            ax.axvline(16, color="0.55", lw=0.8)
        else:
            ax.set_xscale("log")
            ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
            ax.minorticks_off()
        ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("Displacement error (%)")
        ax.set_title(title); ax.legend(fontsize=7, framealpha=0.95)
        fig.savefig(OUT / fn); plt.close(fig)


# ---------------------------------------------------------------- Figs. 3, 4
def fig_fields():
    z = np.load(R2 / "timing" / "linear_extras_v2.snapshot.npz")
    ut, up = z["u_true"], z["u_pred_plain_M16"]
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.6), constrained_layout=True)
    for r, (c, name) in enumerate(((0, "u_x"), (1, "u_y"))):
        vmax = np.abs(ut[..., c]).max()
        for col, (fld, title, cmap, lim) in enumerate((
                (ut[..., c], f"exact ${name}$", "RdBu_r", vmax),
                (up[..., c], f"predicted ${name}$", "RdBu_r", vmax),
                (np.abs(up[..., c] - ut[..., c]), f"$|$error$|$ in ${name}$", "magma", None))):
            ax = axs[r, col]; ax.grid(False)
            im = ax.imshow(fld, origin="lower", extent=(0, 1, 0, 1), cmap=cmap,
                           vmin=-lim if lim else None, vmax=lim)
            ax.set_title(title); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(OUT / "Figure_3_displacement_field_comparison.png"); plt.close(fig)

    phys = PhysicsConfig()
    t = lambda a: torch.tensor(a[None], dtype=torch.float32)
    _, s_true = fd_strain_stress(t(ut), phys); _, s_pred = fd_strain_stress(t(up), phys)
    s_true, s_pred = s_true[0].numpy(), s_pred[0].numpy()
    names = (r"\sigma_{xx}", r"\sigma_{yy}", r"\sigma_{xy}")
    fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.6), constrained_layout=True)
    for c in range(3):
        vmax = np.abs(s_true[..., c]).max()
        for r, (fld, lab) in enumerate(((s_true[..., c], "exact"), (s_pred[..., c], "predicted"))):
            ax = axs[r, c]; ax.grid(False)
            im = ax.imshow(fld, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(f"{lab} ${names[c]}$"); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(OUT / "Figure_4_predicted_stress_components.png"); plt.close(fig)


if __name__ == "__main__":
    fig_pareto(); fig_ablation(); fig_noise_ood(); fig_fields()
    print("wrote Figures 3, 4, 5, 9, 10, 11")
