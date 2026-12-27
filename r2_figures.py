#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_figures.py

The figures of the second revision, drawn from the R2 result files only
(results_revision/r2/summary.json, the timing and evaluation outputs in
results_revision/r2/timing/, and the finite-element mesh errors of
results_revision/ledger.json, which the retraining does not change).  Nothing
is typed in by hand; a missing input raises.

  Figure_1_method_schematic     workflow of the physics-informed spectral DeepONet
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
import json, os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from cmame_extended_study import PhysicsConfig, fd_strain_stress
from r2_timing_tables import timing_name

RES = Path("results_revision")
R2 = RES / "r2"
EVAL = R2 / "timing"                                          # noise and out-of-distribution errors
TIM = Path(os.environ.get("R2_TIMING_DIR", EVAL / "merged"))  # costs: median of the timing passes, from
                                                              # r2_timing_tables.py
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


# ---------------------------------------------------------------- Fig. 1 (schematic)
def fig_schematic():
    fig, ax = plt.subplots(figsize=(11.2, 3.7))
    ax.set_xlim(0, 112); ax.set_ylim(0, 37); ax.axis("off")
    boxes = {  # name: (centre x, centre y, width, height, heading, formula lines)
        "force": (11, 28, 20, 9.5, "Input body-force field", [r"$\mathbf{f}(x,y)=[f_x,\,f_y]$"]),
        "branch": (38, 28, 20, 9.5, "Branch network", [r"$B_\theta(\mathbf{f})$"]),
        "coef": (69, 28, 21, 9.5, "Spectral coefficients", [r"$c^{(x)}_{mn},\ c^{(y)}_{mn}$"]),
        "recon": (100, 28, 23, 9.5, "Sine reconstruction",
                  [r"$\hat{u}_\alpha=\sum_{m,n}c^{(\alpha)}_{mn}\,\phi_{mn}$"]),
        "basis": (38, 8.5, 25, 13, "Boundary-compatible basis",
                  [r"$\phi_{mn}=\sin(m\pi x)\,\sin(n\pi y)$", r"$\hat{\mathbf{u}}=\mathbf{0}$ on $\partial\Omega$"]),
        "res": (69, 8.5, 28, 13, "Physics residual loss",
                [r"$\mathcal{L}_{\mathrm{PDE}}=\langle\|\mathcal{R}(\hat{\mathbf{u}};\mathbf{f})\|_2^2\rangle\,/\,"
                 r"\langle\|\mathbf{f}\|_2^2\rangle$",
                 r"$\mathcal{R}=\nabla\cdot\sigma(\hat{\mathbf{u}})+\mathbf{f}$"]),
        "diag": (100, 8.5, 23, 13, "Training and mechanics\ndiagnostics",
                 [r"$\hat{\mathbf{u}},\ \varepsilon,\ \sigma,\ W,\ \mathcal{R}$"])}
    for x, y, w, h, head, lines in boxes.values():
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc="#f6f7fb", ec=INK, lw=0.9))
        rows = head.split("\n") + lines
        step = 3.3
        for i, t in enumerate(rows):
            ax.text(x, y + step * ((len(rows) - 1) / 2 - i), t, ha="center", va="center", fontsize=8.6, color="black")
    def edge(n, side):
        x, y, w, h = boxes[n][:4]
        return {"r": (x + w / 2, y), "l": (x - w / 2, y), "t": (x, y + h / 2), "b": (x, y - h / 2)}[side]
    for a, sa, b, sb in (("force", "r", "branch", "l"), ("branch", "r", "coef", "l"), ("coef", "r", "recon", "l"),
                         ("branch", "b", "basis", "t"), ("basis", "r", "res", "l"), ("res", "t", "coef", "b"),
                         ("res", "r", "diag", "l"), ("recon", "b", "diag", "t")):
        ax.annotate("", xy=edge(b, sb), xytext=edge(a, sa),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(56, 36, "Physics-informed spectral DeepONet: workflow", ha="center", va="center", fontsize=10.5)
    fig.savefig(OUT / "Figure_1_method_schematic.pdf"); plt.close(fig)


# ---------------------------------------------------------------- Fig. 11 (pareto)
def fig_pareto():
    T = json.loads((TIM / "linear.json").read_text())
    fem_err = {r["res"]: r["err"] for r in json.loads((RES / "ledger.json").read_text())
               if r["bench"] == "A" and r["method"] == "fem"}
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    fx = [r["amortized_ms"] for r in T["fem"]]; fy = [fem_err[r["res"]] for r in T["fem"]]
    ax.plot(fx, fy, "-o", color=INK, label="Q4 FEM, factorization reuse (mesh)")
    for x, y, r in zip(fx, fy, T["fem"]):
        dx, dy, ha = {15: (5, 4, "left"), 57: (4, 5, "left"), 113: (-3, -12, "right")}.get(r["res"], (4, 5, "left"))
        lbl(ax, x, y, f"{r['res'] - 1}$\\times${r['res'] - 1}", dx=dx, dy=dy, ha=ha)
    rom = [r for r in T["rom"]]
    ax.plot([r["field_to_field_ms"] for r in rom], [r["rel_err"] for r in rom], "-s", color=C_ROM,
            label="POD\u2013Galerkin (rank $r$)")
    place = {8: (-6, -2, "right"), 16: (7, -1, "left"), 32: (-7, -3, "right"), 64: (0, -12, "center"),
             128: (7, -3, "left")}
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
        lbl(ax, x, y, f"$M$={M}", dx=7, dy=-6 if M == 16 else 0)
    for prefix, key, mk, name in (("fno", "fno|rel|M16|wd32md12", "P", "FNO"),
                                  ("fno_matched", "fno|rel|M16|wd9md14", "X", "FNO, 14 modes, width 9")):
        x, y = median_single(T, prefix), LIN[key]["test_mean"]
        ax.plot([x], [y], mk, ms=8, color=C_FNO, label=name)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Single-query cost (ms)"); ax.set_ylabel(r"Displacement relative $L^2$ error")
    ax.set_title("Fixed-operator benchmark: error against single-query cost")
    ax.set_ylim(1e-7, 1.5); ax.set_xlim(0.03, 50)
    ax.legend(fontsize=6.8, loc="lower right", bbox_to_anchor=(1.0, 0.12), framealpha=0.95)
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
    ex = json.loads((EVAL / "linear_extras_v2.json").read_text())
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
    z = np.load(EVAL / "linear_extras_v2.snapshot.npz")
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


# ---------------------------------------------------------------- heterogeneous helpers
HET = S["hetero"]["selection"]
REFINE = {f: json.loads((RES / "r1" / "refine" / f"{f}.json").read_text())["errors"] for f in ("smooth", "rough")}
LEARNED_HET = {"smooth": (("fno", "smooth|fno", "P", C_FNO, "FNO"),
                          ("spec_M32", "smooth|spec|field/none|M32|P16", "D", C_SPEC, "Spectral DeepONet, $M$=32"),
                          ("cnn_M32", "smooth|cnn|field/none|M32|P16", "s", C_SPEC, "Spectral, conv. encoder")),
               "rough": (("fno", "rough|fno", "P", C_FNO, "FNO"),
                         ("spec_M64", "rough|spec|field/none|M64|P16", "D", C_SPEC, "Spectral DeepONet, $M$=64"),
                         ("cnn_M64", "rough|cnn|field/none|M64|P16", "s", C_SPEC, "Spectral, conv. encoder"))}


def with_sizes(families, chosen):
    """Insert the size chosen on validation after the first size tried, where they differ."""
    out = []
    for prefix, key, mk, col, name in families:
        out.append((prefix, key, mk, col, name, None))
        if chosen.get(key, key) != key:
            out.append((timing_name(chosen[key]), chosen[key], mk, col, None, prefix))
    return out


def fno_family(keys, first):
    """Timing name and result key of every FNO size tried on one benchmark."""
    return [(timing_name(k), k) for k in keys if k == first or k.startswith(first + "|wd")]


def draw_learned(ax, T, rows, err, sizes=()):
    """A large marker for the first and for the selected size, joined by a line, and
    a small one for every other FNO size tried."""
    pos = {}
    for prefix, key in sizes:
        ax.plot(median_single(T, prefix), err(key), "P", ms=4, color=C_FNO, ls="none")
    for prefix, key, mk, col, name, first in rows:
        pos[prefix] = median_single(T, prefix), err(key)
        if first:
            ax.plot(*zip(pos[first], pos[prefix]), ":", color=col, lw=1.0)
            lbl(ax, *pos[prefix], "chosen size", dx=6, dy=-3)
        ax.plot(*pos[prefix], mk, ms=8, color=col, label=name, mfc="white" if mk == "s" else col, ls="none")


def het_timing(field):
    return json.loads((TIM / f"{field}.json").read_text())


def sv_from_energy(energy):
    e = np.concatenate([[0.0], np.asarray(energy)])
    d = np.clip(np.diff(e), 0, None)
    return np.sqrt(d / d[0])


# ---------------------------------------------------------------- POD spectra
def fig_podspectrum():
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    sv = np.asarray(json.loads((RES / "rom_baseline.json").read_text())["singular_values"])
    ax.semilogy(np.arange(1, len(sv) + 1), sv / sv[0], "-o", ms=3.5, color=INK, label="Manufactured (fixed operator)")
    for field, st in (("smooth", "-"), ("rough", "--")):
        s_ = sv_from_energy(het_timing(field)["pod"]["energy"])[:256]
        ax.semilogy(np.arange(1, len(s_) + 1), s_, st, color=C_ROM, label=f"{field.capitalize()} modulus field")
    ax.axvline(32, color="0.6", lw=0.8)
    lbl(ax, 32, 1e-3, "$2\\times16$ modes", dx=4, dy=0)
    ax.set_xlabel("POD mode index"); ax.set_ylabel("Normalized singular value")
    ax.set_title("POD singular values of the solution families")
    ax.legend(fontsize=7.2, framealpha=0.95)
    fig.savefig(OUT / "Figure_12_pod_spectrum.pdf"); plt.close(fig)


# ---------------------------------------------------------------- ROM against rank
def fig_romcliff():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for field, st in (("smooth", "-s"), ("rough", "--s")):
        T = het_timing(field)
        r = [x["rank"] for x in T["rom"]]
        mfc = "white" if st.startswith("--") else C_ROM
        a.plot(r, [x["rel_err"] for x in T["rom"]], st, color=C_ROM, mfc=mfc, label=f"POD\u2013Galerkin, {field}")
        a.plot(r, [x["projection_floor"] for x in T["rom"]], ":" , color=C_ROM, lw=1.0)
        a.axhline(REFINE[field]["28x28"], color=INK, lw=0.9, ls="--" if field == "rough" else "-")
        lbl(a, r[-1], REFINE[field]["28x28"], f"FEM $28\\times28$, {field}", dx=-4, dy=3 if field == "smooth" else -9,
            ha="right")
        b.plot(r, [x["field_to_field_ms"] for x in T["rom"]], st, color=C_ROM, mfc=mfc, label=f"POD\u2013Galerkin, {field}")
        fem = next(x for x in T["fem"] if x["nodes"] == 29)["field_to_field_ms"]
        b.axhline(fem, color=INK, lw=0.9, ls="--" if field == "rough" else "-")
    lbl(b, r[-1], fem, "FEM $28\\times28$, both fields", dx=0, dy=4, ha="right")
    a.set_yscale("log"); a.set_xlabel("POD rank $r$"); a.set_ylabel(r"Displacement relative $L^2$ error")
    a.set_title("(a) Reduced-model error against rank (dotted: projection floor)")
    b.set_xlabel("POD rank $r$"); b.set_ylabel("Single-query cost (ms)")
    b.set_title("(b) Reduced-model cost against rank")
    a.legend(fontsize=7, framealpha=0.95); b.legend(fontsize=7, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT / "Figure_13_rom_cliff.pdf"); plt.close(fig)


# ---------------------------------------------------------------- smooth and rough planes
def fig_crossover():
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.0), sharey=True)
    for ax, field, title in ((axs[0], "smooth", "(a) Smooth modulus field"), (axs[1], "rough", "(b) Rough modulus field")):
        T = het_timing(field)
        ax.plot([x["field_to_field_ms"] for x in T["rom"]], [x["rel_err"] for x in T["rom"]], "-s", color=C_ROM,
                label="POD\u2013Galerkin (rank $r$)")
        for x in T["rom"]:
            if x["rank"] in (32, 128, 512):
                below = field == "smooth" and x["rank"] == 128
                lbl(ax, x["field_to_field_ms"], x["rel_err"], f"$r$={x['rank']}", dx=-5 if below else 5,
                    dy=-9 if below else 5, ha="right" if below else "left")
        fem = sorted(T["fem"], key=lambda x: x["nodes"])
        fy = [REFINE[field][f"{x['nodes'] - 1}x{x['nodes'] - 1}"] for x in fem]
        ax.plot([x["field_to_field_ms"] for x in fem], fy, "-o", color=INK, label="Q4 FEM per query (mesh)")
        for x, y in zip(fem, fy):
            lbl(ax, x["field_to_field_ms"], y, f"{x['nodes'] - 1}$\\times${x['nodes'] - 1}",
                **({15: dict(dx=-5, dy=-10, ha="right") if field == "smooth" else dict(dx=7, dy=-2),
                       29: dict(dx=2, dy=-14, ha="right")}.get(x["nodes"], dict(dx=-7, dy=-4, ha="right"))))
        draw_learned(ax, T, with_sizes(LEARNED_HET[field], S["hetero"]["size"]), lambda k: HET[k]["test_mean"],
                     fno_family(HET, f"{field}|fno"))
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Single-query cost (ms)"); ax.set_title(title)
        ax.legend(fontsize=6.8, framealpha=0.95, loc="lower left")
    axs[0].set_ylabel(r"Displacement relative $L^2$ error")
    fig.tight_layout()
    fig.savefig(OUT / "Figure_14_crossover.pdf"); plt.close(fig)


# ---------------------------------------------------------------- finite strain
def fig_nonlinear():
    T = json.loads((TIM / "nonlinear.json").read_text())
    NL = S["nonlinear"]; c = NL["classical"]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    rows = [x for x in c["rank_sweep_by_n0"]["2"] if f"pod_galerkin_r{x['r']}|n0=2" in T["classical"]]
    xs = [T["classical"][f"pod_galerkin_r{x['r']}|n0=2"]["median_ms"] for x in rows]
    ys = [x["test"] for x in rows]
    ax.plot(xs, ys, "-s", color=C_ROM, label="POD\u2013Galerkin, 2 increments (rank $r$)")
    for x, y, rw in zip(xs, ys, rows):
        lbl(ax, x, y, f"$r$={rw['r']}", dx=6, dy=-2)
    dk = next(k for k in T["classical"] if k.startswith("pod_deim") and k.endswith("n0=2"))
    dv = c["increments"][dk.split("|")[0]]["2"]
    ax.plot([T["classical"][dk]["median_ms"]], [dv["err"]], "^", color=C_ROM, mfc="white", ms=8,
            label=f"POD\u2013DEIM, $r$=32, $m$=256 ({dv['div']} diverged)")
    newton = T["classical"]["newton_fem|n0=3"]["median_ms"]
    ax.axvline(newton, color=INK, ls="--", lw=1.0)
    ax.annotate(f"Newton-FEM reference, 3 increments ({newton:.0f} ms)", xy=(newton, 0.5),
                xycoords=("data", "axes fraction"), rotation=90, fontsize=7.2, color=INK,
                ha="left", va="center", xytext=(3, 0), textcoords="offset points")
    fam = (("fno", "fno|rel", "P", C_FNO, "FNO"), ("spec", "spec|field/global", "D", C_SPEC, "Spectral DeepONet, $M$=64"))
    draw_learned(ax, T, with_sizes(fam, {"fno|rel": NL["fno_selected"], "spec|field/global": NL["spec_selected"]}),
                 lambda k: NL[k]["test"][0], fno_family(NL, "fno|rel"))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Single-query cost (ms)"); ax.set_ylabel(r"Displacement relative $L^2$ error")
    ax.set_title("Finite-strain hyperelasticity: error against single-query cost")
    ax.set_xlim(0.25, 400)
    ax.legend(fontsize=6.8, framealpha=0.95, loc="lower left")
    fig.savefig(OUT / "Figure_15_nonlinear.pdf"); plt.close(fig)


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["schematic", "linear", "hetero", "nonlinear"]
    if "schematic" in todo:
        fig_schematic()
        print("wrote Figure 1")
    if "linear" in todo:
        fig_pareto(); fig_ablation(); fig_noise_ood(); fig_fields()
        print("wrote Figures 3, 4, 5, 9, 10, 11")
    if "hetero" in todo:
        fig_podspectrum(); fig_romcliff(); fig_crossover()
        print("wrote Figures 12, 13, 14")
    if "nonlinear" in todo:
        fig_nonlinear()
        print("wrote Figure 15")
