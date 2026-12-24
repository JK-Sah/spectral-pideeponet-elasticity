#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_timing_tables.py

Merge the interleaved timing passes and print the LaTeX rows and derived
figures that quote a cost, so that no timing is typed by hand.

Input : results_revision/r2/timing/timing_<bench>_kaggle_*.json (three passes of
        r2_timing_{linear,hetero,nonlinear}.py), summary.json, and the training
        minutes of the selected runs.
Output: results_revision/r2/timing/merged/<bench>.json, the element-wise median
        over the passes in the layout of a single pass (read by r2_figures.py),
        with the spread of the passes under "passes".

    python r2_timing_tables.py            # merge, print rows and derived values
    python r2_timing_tables.py --check    # also report rows missing from the .tex
"""
import argparse
import json
from pathlib import Path

import numpy as np

R2 = Path("results_revision/r2")
TIM = R2 / "timing"
TEX = Path("../CompMech_submission_ready/main_cm_sn.tex")
BENCH = ("linear", "smooth", "rough", "nonlinear")

CORPUS_HET_S = 25 * 60.0        # 2,000 refined-mesh reference solves, CPU time
N_CORPUS_NL = 1987              # Newton solves of the finite-strain corpus, six increments
OFF_ROM_LIN_S = 0.11            # 200 snapshots and one SVD
OFF_ROM_HET_S, OFF_ROM_NL_S, OFF_DEIM_NL_S = 1.0, 0.9, 7.1


def median_tree(objs, path=""):
    """Element-wise median of equally structured results; labels must agree."""
    o = objs[0]
    if isinstance(o, dict):
        return {k: median_tree([x[k] for x in objs], f"{path}/{k}") for k in o}
    if isinstance(o, list):
        return [median_tree([x[i] for x in objs], f"{path}[{i}]") for i in range(len(o))]
    if isinstance(o, float) and not isinstance(o, bool):
        return float(np.median(objs))
    if any(x != o for x in objs):
        raise SystemExit(f"passes disagree at {path}: {objs}")
    return o


def costs(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from costs(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from costs(v, f"{path}[{i}]")
    elif isinstance(o, float) and path.endswith(("_ms", "per_sample")) and "/setup" not in path \
            and "R1_convention" not in path and "solve_only" not in path:
        yield path, o


def merge(bench):
    files = sorted(TIM.glob(f"timing_{bench}_kaggle_*.json"))
    if len(files) != 3:
        raise SystemExit(f"{bench}: expected three passes, found {len(files)}")
    D = [json.loads(p.read_text()) for p in files]
    m = median_tree(D)
    dev = {}
    for rows in zip(*(list(costs(d)) for d in D)):
        v = np.array([r[1] for r in rows])
        dev[f"{bench}{rows[0][0]}"] = (float(np.median(v)), float(np.abs(v / np.median(v) - 1).max()))
    m["passes"] = dict(files=[p.name for p in files], reported="median over the passes",
                       max_deviation_from_median={k: d for k, (_, d) in dev.items()})
    out = TIM / "merged"
    out.mkdir(exist_ok=True)
    (out / f"{bench}.json").write_text(json.dumps(m, indent=1))
    return m, dev


def minutes(pattern):
    """Training time of one configuration, median over its three seeds."""
    v = [json.loads(p.read_text())["minutes"] for p in sorted(R2.glob(pattern))]
    if len(v) != 3:
        raise SystemExit(f"{pattern}: {len(v)} runs")
    return float(np.median(v))


def sig(x, n=3):
    """n significant digits, no exponent, trailing zeros kept."""
    d = max(0, n - 1 - int(np.floor(np.log10(abs(x)))))
    return f"{x:.{d}f}"


def ms(x):
    return sig(x, 3) if x < 1 or x >= 10 else f"{x:.2f}"


def big(n):
    """Break-even counts, two significant digits: 4{,}700 or 1.3\\times10^{6}."""
    e = int(np.floor(np.log10(n)))
    if e >= 5:
        return f"$\\sim{n / 10 ** e:.1f}\\times10^{{{e}}}$"
    r = int(round(n, 1 - e))
    return "$\\sim$" + f"{r:,}".replace(",", "{,}")


def param_mb(n_params, kind):
    """Single-precision size; the FNO's spectral weights are complex."""
    if kind == "fno":
        from r2_common import FNO2dRef
        for ch in (2, 3):
            for md, w in ((12, 32), (14, 9)):
                m = FNO2dRef(ch, 2, modes=md, width=w, n_layers=4, padding=9)
                if sum(p.numel() for p in m.parameters()) == n_params:
                    return sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6
        raise SystemExit(f"no FNO with {n_params} parameters")
    return 4 * n_params / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    M, dev = {}, {}
    for b in BENCH:
        M[b], d = merge(b)
        dev.update(d)
    rows, derived = [], {}

    # ------------------------------------------------------ fixed operator
    L = M["linear"]
    fem = {r["res"] - 1: r for r in L["fem"]}
    ref = fem[28]["amortized_ms"]
    rom = {r["rank"]: r for r in L["rom"]}[32]["field_to_field_ms"]
    cf = L["closed_form"]
    lrn = {k.split("|")[0]: v for k, v in L["learned"].items()}
    be = lambda off_s, q: big(1e3 * off_s / (ref - q)) if q < ref else "never"
    t16, t64 = minutes("linear/plain_fieldN_M16_w0_s4*.json"), minutes("linear/plain_fieldN_M64_w0_s4*.json")
    rows += [
        f"$\\mathbf{{{ms(cf['numpy_single_ms'])}}}$ (NumPy), {ms(cf['torch_single_ms'])} (PyTorch) &",
        f"$\\mathbf{{{sig(cf['torch_batched_ms_per_sample'], 2)}}}$ & one least-squares solve & $<10^{{2}}$ \\\\",
        f"POD--Galerkin ROM ($r{{=}}32$) & 0.0099 & {sig(rom, 2)} & --- &",
        f"200 snapshots $+$ SVD, 0.11\\,s & {be(OFF_ROM_LIN_S, rom)} \\\\",
        f"Q4 FEM $28\\times28$       & 0.0099 & {sig(ref, 2)} / {sig(fem[28]['solve_ms'], 2)} / "
        f"{fem[28]['per_query_ms']:.2f} & --- &",
        f"one factorization, {fem[28]['setup_ms'] / 1e3:.3f}\\,s & reference \\\\",
        f"Q4 FEM $56\\times56$       & 0.0025 & {fem[56]['amortized_ms']:.2f} & --- & one factorization, "
        f"{fem[56]['setup_ms'] / 1e3:.2f}\\,s & --- \\\\"]
    for tag, name in (("fno", "FNO"), ("fno_matched", "FNO, 14 modes"), ("plain_M16", "M=16"), ("plain_M64", "M=64")):
        v = lrn[tag]
        s, bt = v["single_query_ms"], v["batched_ms_per_sample"]
        off = {"plain_M16": t16, "plain_M64": t64}.get(tag)
        derived[f"ledgerA {name}"] = f"{ms(s)} & {ms(bt)} & {'' if off is None else f'{off:.1f} min'} & " \
                                     f"{'never' if bt >= ref else be(60 * off, bt)}"
        rows.append(f"& {ms(s)} & {ms(bt)} & ")
    for n in (14, 28, 56, 112):
        derived[f"timing FEM {n}"] = f"{ms(fem[n]['amortized_ms'])} | {ref / fem[n]['amortized_ms']:.2f}x"
    derived["timing ROM 32"] = f"{ref / rom:.1f}x"
    derived["timing closed form"] = (f"NumPy {ref / cf['numpy_single_ms']:.0f}x, PyTorch "
                                     f"{ref / cf['torch_single_ms']:.1f}x / {ref / cf['torch_batched_ms_per_sample']:.0f}x")
    for tag, v in lrn.items():
        derived[f"timing {tag}"] = f"{ref / v['single_query_ms']:.2f}x / {ref / v['batched_ms_per_sample']:.2f}x"
    s16 = lrn["plain_M16"]
    derived["spectral single/batched"] = f"{s16['single_query_ms'] / s16['batched_ms_per_sample']:.0f}"
    derived["PyTorch overhead ms"] = f"{cf['torch_single_ms'] - cf['numpy_single_ms']:.3f}"
    derived["FNO / FEM 28 single, batched"] = f"{lrn['fno']['single_query_ms'] / ref:.0f}, " \
                                              f"{lrn['fno']['batched_ms_per_sample'] / ref:.1f}"
    e56, e112, efno = 0.0025, 0.0006, 0.00123
    k = np.log(fem[112]["amortized_ms"] / fem[56]["amortized_ms"]) / np.log(e112 / e56)
    derived["FEM cost at the FNO's error (interpolated)"] = f"{fem[56]['amortized_ms'] * (efno / e56) ** k:.1f} ms"

    # ------------------------------------------------------ heterogeneous
    for field in ("smooth", "rough"):
        T = M[field]
        f = {x["nodes"] - 1: x["field_to_field_ms"] for x in T["fem"]}
        R = {x["rank"]: x for x in T["rom"]}
        derived[f"{field} FEM"] = {n: ms(v) for n, v in f.items()}
        derived[f"{field} ROM"] = {r: (ms(x["field_to_field_ms"]), f"{100 * x['rel_err']:.2f}%",
                                       f"floor {100 * x['projection_floor']:.2f}%") for r, x in R.items()}
        derived[f"{field} learned"] = {k.split("|")[0]: (ms(v["single_query_ms"]), ms(v["batched_ms_per_sample"]))
                                       for k, v in T["learned"].items()}
    T = M["smooth"]
    f28 = {x["nodes"] - 1: x["field_to_field_ms"] for x in T["fem"]}
    R = {x["rank"]: x for x in T["rom"]}
    beh = lambda off_s, q: big(1e3 * (CORPUS_HET_S + off_s) / (f28[28] - q)) if q < f28[28] else "never"
    for r, e in ((128, "$\\mathbf{0.0099}$"), (64, "0.0349"), (32, "0.137 ")):
        q = R[r]["field_to_field_ms"]
        rows.append(f"POD--Galerkin ROM ($r={r}$){' ' * (6 if r > 99 else 7)}& {e} & --- & {ms(q)} & --- & "
                    f"{1458 * r * 8 / 1e6:.2f} & 1.0\\,s (POD) & {beh(OFF_ROM_HET_S, q)} \\\\")
    for n, e in ((14, "0.037 "), (28, "0.0086")):
        rows.append(f"Q4 FEM (${n}\\times{n}$, per query) & {e} & --- & {ms(f28[n])} & --- & --- & --- & "
                    f"{'---' if n == 14 else 'reference'} \\\\")
    H = {k.split("|")[0]: v for k, v in T["learned"].items()}
    for lab, err, fl, tag, pat, dev_ in (
            ("FNO ($w_\\mathrm{PDE}=30$)       ", "$0.0434\\pm0.0011$", "---", "fno", "smooth_fno_w30_s4*", "GPU"),
            ("FNO ($w_\\mathrm{PDE}=0$)        ", "$0.0688\\pm0.0019$", "---", "fno", "smooth_fno_w0_s4*", "GPU"),
            ("Spectral, conv.\\ encoder ($M{=}32$, 0)", "$0.0945\\pm0.0007$", "0.033", "cnn_M32", "smooth_cnnFN_M32_w0_s4*", "CPU"),
            ("Spectral ($M{=}16$, 0)          ", "$0.162\\pm0.001$", "0.120", "spec_M16", "smooth_specFN_M16_P16_w0_s4*", "CPU"),
            ("Spectral ($M{=}32$, $10^{-2}$)  ", "$0.108\\pm0.001$", "0.033", "spec_M32", "smooth_specFN_M32_P16_w1e-2_s4*", "CPU"),
            ("Spectral ($M{=}64$, $10^{-2}$)  ", "$0.108\\pm0.002$", "0.0074", "spec_M64", "smooth_specFN_M64_P16_w1e-2_s4*", "CPU"),
            ("Spectral ($M{=}100$, 0)         ", "$0.108\\pm0.001$", "0.0039", "spec_M100", "smooth_specFN_M100_P16_w0_s4*", "CPU"),
            ("Spectral, anchored ($M{=}16$, 0)", "$0.169\\pm0.001$", "0.120", "anchored_M16", "smooth_anchoredFN_M16_P16_w0_s4*", "CPU")):
        v, t = H[tag], minutes(f"hetero/{pat}.json")
        rows.append(f"{lab} & {err} & {fl} & {ms(v['single_query_ms'])} & {ms(v['batched_ms_per_sample'])} & "
                    f"{param_mb(v['n_params'], 'fno' if tag == 'fno' else 'spec'):.2f} & {t:.0f}\\,min {dev_} & "
                    f"{beh(60 * t, v['single_query_ms'])} \\\\")

    # ------------------------------------------------------ finite strain
    C = {k: v["median_ms"] for k, v in M["nonlinear"]["classical"].items()}
    N = {k.split("|")[0]: v for k, v in M["nonlinear"]["learned"].items()}
    newton, corpus = C["newton_fem|n0=3"], N_CORPUS_NL * C["newton_fem|n0=6"] / 1e3
    ben = lambda off_s, q: big(1e3 * (corpus + off_s) / (newton - q))
    rows.append(f"Newton-FEM (reference)        & 0 (reference) & {ms(newton)} & --- & --- & --- \\\\")
    for r, e in ((16, "0.0880"), (32, "0.0294"), (48, "0.0132"), (64, "0.0070"), (96, "0.0029"), (128, "\\textbf{0.0015}")):
        q = C[f"pod_galerkin_r{r}|n0=2"]
        lab = f"POD--Galerkin ($r{{=}}{r}$)"
        rows.append(f"{lab:29s} & {e} & {ms(q)} & --- & 0.9\\,s (POD) & {ben(OFF_ROM_NL_S, q)} \\\\")
    q = C["pod_deim_r32_m256|n0=2"]
    rows.append(f"POD--DEIM ($r{{=}}32$, $m{{=}}256$) & 0.0384 (5 diverged) & {ms(q)} & --- & 7.1\\,s & {ben(OFF_DEIM_NL_S, q)} \\\\")
    for lab, e, tag, pat in (("FNO                          ", "$0.0212\\pm0.0007$", "fno", "nl_fno_s*"),
                             ("Spectral DeepONet ($M{=}64$) ", "$0.0267\\pm0.0001$", "spec", "nl_specFG_s*")):
        v, t = N[tag], minutes(f"nonlinear/{pat}.json")
        rows.append(f"{lab} & {e} & {ms(v['single_query_ms'])} & {ms(v['batched_ms_per_sample'])} & "
                    f"{t:.0f}\\,min GPU & {ben(60 * t, v['single_query_ms'])} \\\\")
    for m_ in ("newton_fem", "pod_galerkin_r32", "pod_deim_r32_m256"):
        derived[f"increments {m_}"] = {n: ms(C[f"{m_}|n0={n}"]) for n in (1, 2, 3, 6)}
    derived["finite-strain corpus s"] = f"{corpus:.0f}"
    g = lambda r: C[f"pod_galerkin_r{r}|n0=2"]
    fno, spec = N["fno"]["single_query_ms"], N["spec"]["single_query_ms"]
    derived["finite-strain ratios"] = (f"r32/spec {g(32) / spec:.0f}, deim/spec {q / spec:.0f}, r48/fno {g(48) / fno:.1f}, "
                                       f"r128/fno {g(128) / fno:.1f}, r128/r32 {g(128) / g(32):.2f}, r32/fno {g(32) / fno:.1f}")

    # ------------------------------------------------------ spread, platforms
    d = np.array([x for _, x in dev.values()])
    over = [(x, k) for k, (m, x) in dev.items() if m >= 1]
    under = [(x, k) for k, (m, x) in dev.items() if m < 1]
    derived["passes"] = (f"{(d <= .1).sum()} of {len(d)} within 10%; median {100 * np.median(d):.0f}%; largest above 1 ms "
                         f"{max(over)}, below 1 ms {max(under)}")
    X = json.loads((TIM / "linear.json").read_text())           # exclusive Xeon Gold 6150 allocation, 4 threads
    xl = lambda t: np.median([v["single_query_ms"] for k, v in X["learned"].items() if k.split("|")[0] == t])
    pair = {"closed form NumPy": (cf["numpy_single_ms"], X["closed_form"]["numpy_single_ms"]),
            "ROM r=32": (rom, {r["rank"]: r for r in X["rom"]}[32]["field_to_field_ms"]),
            "closed form PyTorch": (cf["torch_single_ms"], X["closed_form"]["torch_single_ms"]),
            **{t: (lrn[t]["single_query_ms"], xl(t)) for t in lrn},
            **{f"FEM {r['res'] - 1}": (fem[r["res"] - 1]["amortized_ms"], r["amortized_ms"]) for r in X["fem"]}}
    here, there = (sorted(pair, key=lambda k: pair[k][i]) for i in (0, 1))
    derived["Xeon check"] = (f"same order: {here == there}; Xeon / here "
                             f"{min(x / h for h, x in pair.values()):.2f}-{max(x / h for h, x in pair.values()):.2f}")
    if here != there:
        derived["Xeon order"], derived["order here"] = there, here

    derived["same cost at 2 threads, Xeon 4 threads"] = {k: f"{h:.3g} / {x:.3g}" for k, (h, x) in pair.items()}

    print("%% ---- rows ----")
    print("\n".join(rows))
    print("%% ---- derived ----")
    for k, v in derived.items():
        print(f"{k}: {v}")
    if a.check:
        squash = lambda s: " ".join(s.split())
        tex = squash(TEX.read_text())
        miss = [r for r in rows if squash(r) not in tex]
        print(f"\n[check] {len(rows) - len(miss)}/{len(rows)} generated rows are in the manuscript")
        for r in miss:
            print("  missing:", r)
        raise SystemExit(bool(miss))


if __name__ == "__main__":
    main()
