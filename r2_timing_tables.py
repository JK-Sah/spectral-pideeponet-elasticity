#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_timing_tables.py

Merge the interleaved timing passes and print the LaTeX rows and derived
figures that quote a cost, so that no timing is typed by hand.

Input : results_revision/r2/timing/session/timing_<bench>_pass*.json (three
        interleaved passes of r2_timing_{linear,hetero,nonlinear}.py over every
        method and network size, one session on one machine), machine.json,
        summary.json, and the training minutes of the selected runs.
        timing_<bench>_kaggle_*.json, an earlier session on another processor,
        is compared with it and quoted nowhere else.
Output: results_revision/r2/timing/merged/<bench>.json, the element-wise median
        over the passes in the layout of a single pass (read by r2_figures.py),
        with the spread of the passes under "passes".

    python r2_timing_tables.py            # merge, print rows and derived values
    python r2_timing_tables.py --check    # also report rows missing from the .tex
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

R2 = Path("results_revision/r2")
TIM = R2 / "timing"
TEX = Path("../CompMech_submission_ready/main_cm_sn.tex")
BENCH = ("linear", "smooth", "rough", "nonlinear")

# one-time costs measured on the cluster when the data were generated (Xeon Gold 6150)
CORPUS_HET_S = 25 * 60.0        # 2,000 refined-mesh reference solves, CPU time
N_CORPUS_NL = 1987              # Newton solves of the finite-strain corpus, six increments
OFF_ROM_LIN_S = 0.11            # 200 snapshots and one SVD
OFF_ROM_NL_S, OFF_DEIM_NL_S = 0.9, 7.1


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


def load_passes(pattern):
    files = sorted(TIM.glob(pattern))
    if len(files) != 3:
        raise SystemExit(f"{pattern}: expected three passes, found {len(files)}")
    return files, [json.loads(p.read_text()) for p in files]


def merge(bench):
    files, D = load_passes(f"session/timing_{bench}_pass*.json")
    m = median_tree(D)
    for v in m["learned"].values():             # these networks are untrained: only their cost means anything
        v.update(rel_err=None, untrained=True)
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


def other_processor(bench, m):
    """Cost here / cost in the earlier session on another processor, for everything
    timed in both.  That session ran the FNOs in the reference layout, so the
    comparison uses the same layout."""
    _, D = load_passes(f"timing_{bench}_kaggle_*.json")
    old, new = dict(costs(median_tree(D))), dict(costs(m))
    for k, v in m["learned"].items():
        if v["reference_layout"]:
            new[f"/learned/{k}/single_query_ms"] = v["reference_layout"]["single"]
            new[f"/learned/{k}/batched_ms_per_sample"] = v["reference_layout"]["batched"]
    return {k: (new[k], v) for k, v in old.items() if k in new}


def timing_name(cfg):
    """Name of a configuration of summary.json in the timing files."""
    part = cfg.split("|")
    size = [x for x in part if re.fullmatch(r"wd\d+md\d+", x)]
    wide = [x for x in part if re.fullmatch(r"h\d+", x)]
    if "fno" in part:
        return "fno" if not size or size[0] == "wd32md12" else "fno_" + size[0].replace("wd", "w").replace("md", "m")
    kind = next(x for x in part if x in ("spec", "cnn", "plain", "anchored"))
    trunk = next((x for x in part if re.fullmatch(r"M\d+", x)), "")
    if part[0] == "spec":                                # finite strain: one trunk size was timed, M = 64
        return "spec" + (f"_{wide[0]}" if wide and wide[0] != "h256" else "")
    return f"{kind}_{trunk}" + (f"_{wide[0]}" if wide else "")


def pm(mean, std, d=4):
    return f"${mean:.{d}f}\\pm{std:.{d}f}$"


def minutes_of(files):
    """Median training time of the listed runs (names without folder), and the device."""
    rs = [json.loads(p.read_text()) for f in files for p in R2.glob(f"*/{Path(f).name}")]
    if len(rs) != 3:
        raise SystemExit(f"{files}: {len(rs)} runs")
    dev = {"GPU" if "cuda" in str(r["args"].get("device")) else "CPU" for r in rs}
    if len(dev) != 1:
        raise SystemExit(f"{files}: trained on {dev}")
    return float(np.median([r["minutes"] for r in rs])), dev.pop()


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
            for md, w in ((12, 32), (14, 9), (16, 32), (19, 32), (12, 64), (16, 64), (19, 64)):
                m = FNO2dRef(ch, 2, modes=md, width=w, n_layers=4, padding=9)
                if sum(p.numel() for p in m.parameters()) == n_params:
                    return sum(p.numel() * p.element_size() for p in m.parameters()) / 1e6
        raise SystemExit(f"no FNO with {n_params} parameters")
    return 4 * n_params / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    M, dev, other = {}, {}, {}
    S = json.loads((R2 / "summary.json").read_text())
    for b in BENCH:
        M[b], d = merge(b)
        other.update({f"{b}{k}": v for k, v in other_processor(b, M[b]).items()})
        dev.update(d)
    rows, derived = [], {}
    derived["processor"] = json.loads((TIM / "session" / "machine.json").read_text())["cpu"]
    derived["FNO reference layout / stored layout, single and batched"] = {
        f"{b} {k.split('|')[0]}": f"{v['reference_layout']['single'] / v['single_query_ms']:.2f}, "
                                  f"{v['reference_layout']['batched'] / v['batched_ms_per_sample']:.2f}"
        for b in BENCH for k, v in M[b]["learned"].items() if v["reference_layout"]}

    # ------------------------------------------------------ fixed operator
    L = M["linear"]
    fem = {r["res"] - 1: r for r in L["fem"]}
    ref = fem[28]["amortized_ms"]
    rom = {r["rank"]: r for r in L["rom"]}[32]["field_to_field_ms"]
    cf = L["closed_form"]
    lrn = {k.split("|")[0]: v for k, v in L["learned"].items()}
    be = lambda off_s, q: big(1e3 * off_s / (ref - q)) if q < ref else "never"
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
    for tag, lab, err, pattern in (
            ("fno", "FNO ($w_\\mathrm{PDE}{=}10^{-3}$)", "0.0012", "fno_wd32_w1e-3"),
            ("fno_matched", "FNO, 14 modes, width 9 ($w_\\mathrm{PDE}{=}10^{-2}$)", "0.0020", "fno_wd9_md14_w1e-2"),
            ("plain_M16", "Spectral DeepONet ($M{=}16$, $w_\\mathrm{PDE}{=}0$)", "0.0024", "plain_fieldN_M16_w0"),
            ("plain_M16_h512", "Spectral DeepONet ($M{=}16$, width 512, $w_\\mathrm{PDE}{=}0$)", "0.0021", "plain_fieldN_M16h512_w0"),
            ("plain_M64", "Spectral DeepONet ($M{=}64$, $w_\\mathrm{PDE}{=}0$)", "0.0034", "plain_fieldN_M64_w0")):
        v = lrn[tag]
        s, bt = v["single_query_ms"], v["batched_ms_per_sample"]
        t, dev_ = minutes_of([f"{pattern}_s{k}.json" for k in (42, 43, 44)])
        rows.append(f"{lab} & {err} & {ms(s)} & {ms(bt)} & {f'{t:.0f}' if t >= 10 else f'{t:.1f}'}\\,min {dev_} & "
                    f"{'never' if bt >= ref else be(60 * t, bt)} \\\\")
    x_ = lambda q: "1$\\times$ (reference)" if q == ref else f"{sig(ref / q, 2)}$\\times$"
    for n, e in ((14, "0.0411"), (28, "0.0099"), (56, "0.0025"), (112, "0.0006")):
        q = fem[n]["amortized_ms"]
        rows.append(f"FEM Q4, ${n}\\times{n}$ mesh & SciPy (SuperLU) & {e} & {ms(q)} & --- & {x_(q)} \\\\")
    rows += [f"POD--Galerkin ($r{{=}}32$) & NumPy/SciPy (LAPACK) & 0.0099 & {ms(rom)} & --- & {x_(rom)} \\\\",
             f"Closed-form read-out & NumPy & $4\\times10^{{-7}}$ & \\textbf{{{ms(cf['numpy_single_ms'])}}} & --- & "
             f"{x_(cf['numpy_single_ms'])} \\\\",
             f"Closed-form read-out & PyTorch & $4\\times10^{{-7}}$ & {ms(cf['torch_single_ms'])} & "
             f"\\textbf{{{sig(cf['torch_batched_ms_per_sample'], 2)}}} & {x_(cf['torch_single_ms'])} / "
             f"{x_(cf['torch_batched_ms_per_sample'])} \\\\"]
    for tag, lab, err in (("plain_M16", "Spectral DeepONet ($M{=}16$)", "0.0024"),
                          ("plain_M16_h512", "Spectral DeepONet ($M{=}16$, width 512)", "0.0021"),
                          ("fno_matched", "FNO, 14 modes, width 9", "0.0020"), ("fno", "FNO", "0.0012")):
        s, bt = lrn[tag]["single_query_ms"], lrn[tag]["batched_ms_per_sample"]
        rows.append(f"{lab} & PyTorch & {err} & {ms(s)} & {ms(bt)} & {x_(s)} / {x_(bt)} \\\\")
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
    svd = T["pod"]["svd_s"]
    for r, e in ((128, "$\\mathbf{0.0099}$"), (64, "0.0349"), (32, "0.137 ")):
        q = R[r]["field_to_field_ms"]
        rows.append(f"POD--Galerkin ROM ($r={r}$){' ' * (6 if r > 99 else 7)}& {e} & --- & {ms(q)} & --- & "
                    f"{1458 * r * 8 / 1e6:.2f} & {svd:.1f}\\,s (POD) & {beh(svd, q)} \\\\")
    for n, e in ((14, "0.037 "), (28, "0.0086")):
        rows.append(f"Q4 FEM (${n}\\times{n}$, per query) & {e} & --- & {ms(f28[n])} & --- & --- & --- & "
                    f"{'---' if n == 14 else 'reference'} \\\\")
    H = {k.split("|")[0]: v for k, v in T["learned"].items()}
    sel, chosen = S["hetero"]["selection"], S["hetero"]["size"]
    wlab = lambda w: "0" if w == 0 else f"$10^{{{int(np.log10(w))}}}$" if np.log10(w) % 1 == 0 else f"{w:g}"
    for lab, cfg, w, fl, d in (
            ("FNO", "smooth|fno", None, "---", 4),
            ("FNO", "smooth|fno", 0.0, "---", 4),
            ("Spectral, conv.\\ encoder ($M{=}32$", "smooth|cnn|field/none|M32|P16", None, "0.033", 4),
            ("Spectral ($M{=}16$", "smooth|spec|field/none|M16|P16", None, "0.120", 3),
            ("Spectral ($M{=}32$", "smooth|spec|field/none|M32|P16", None, "0.033", 3),
            ("Spectral ($M{=}64$", "smooth|spec|field/none|M64|P16", None, "0.0074", 3),
            ("Spectral ($M{=}100$", "smooth|spec|field/none|M100|P16", None, "0.0039", 3),
            ("Spectral, anchored ($M{=}16$", "smooth|anchored|field/none|M16|P16", None, "0.120", 3)):
        cfg = chosen.get(cfg, cfg)
        s = sel[cfg]
        w = s["w_star"] if w is None else w
        files = s["files_by_w"][str(w)]
        e = [json.loads((R2 / "hetero" / Path(f).name).read_text())["test"]["rel_l2_u"] for f in files]
        v = H[timing_name(cfg)]
        t, dev_ = minutes_of(files)
        lab = (f"FNO ($w_\\mathrm{{PDE}}={w:g}$)" if lab == "FNO" else
               lab + (", width " + cfg.rsplit("|h", 1)[1] if "|h" in cfg else "") + f", {wlab(w)})")
        rows.append(f"{lab} & {pm(np.mean(e), np.std(e), d)} & {fl} & {ms(v['single_query_ms'])} & "
                    f"{ms(v['batched_ms_per_sample'])} & {param_mb(v['n_params'], 'fno' if 'fno' in cfg else 'spec'):.2f} & "
                    f"{t:.0f}\\,min {dev_} & {beh(60 * t, v['single_query_ms'])} \\\\")
    # every size tried, both modulus fields and finite strain: error, cost, storage, training
    def fno_size_row(first, wd, md, val, test, std, v, t, chosen_):
        size = f"{wd}/{md}"
        return (f"{first} & {'$' + chr(92) + 'mathbf{' + size + '}$' if chosen_ else size} & {100 * val:.2f} & "
                f"${100 * test:.2f}\\pm{100 * std:.2f}$ & {ms(v['single_query_ms'])} & "
                f"{ms(v['reference_layout']['single'])} & {ms(v['batched_ms_per_sample'])} & "
                f"{param_mb(v['n_params'], 'fno'):.1f} & {t:.0f}\\,min \\\\")
    fno_sizes, wdmd = [], lambda k: tuple(map(int, re.search(r"wd(\d+)md(\d+)", k).groups())) if "wd" in k else (32, 12)
    for cfg, s in sel.items():
        name = timing_name(cfg)
        base = re.sub(r"\|(wd\d+md\d+|h\d+)$", "", cfg)
        T_ = {k.split("|")[0]: v for k, v in M[cfg.split("|")[0]]["learned"].items()}
        if base in chosen and name in T_:
            v = T_[name]
            t, dev_ = minutes_of(s["files"])
            if "|fno" in cfg:
                fno_sizes.append(((cfg.split("|")[0] == "rough", *wdmd(cfg)), fno_size_row(
                    f"{cfg.split('|')[0].capitalize()} modulus", *wdmd(cfg), s["val_star"], s["test_mean"], s["test_std"],
                    v, t, chosen[base] == cfg)))
            derived[f"size {cfg}{' <- chosen' if chosen[base] == cfg else ''}"] = (
                f"w {s['w_star']:g}, val {100 * s['val_star']:.2f}, test {100 * s['test_mean']:.2f} +- {100 * s['test_std']:.2f} %, "
                f"{ms(v['single_query_ms'])} / {ms(v['batched_ms_per_sample'])} ms, "
                f"{param_mb(v['n_params'], 'fno' if 'fno' in cfg else 'spec'):.1f} MB, {t:.0f} min {dev_}")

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
    NL = S["nonlinear"]
    nfiles = {}
    for q_ in sorted((R2 / "nonlinear").glob("nl_*.json")):
        a_ = json.loads(q_.read_text())["args"]
        nfiles.setdefault((a_["model"], a_["loss"], a_.get("norm", "feature") if a_["model"] == "spec" else "",
                           a_["trunk"], a_["hidden"], a_["fno_width"], a_["fno_modes"]), []).append(q_.name)
    learned_nl = {}
    for m_, v in NL.items():
        if not (isinstance(v, dict) and "val" in v) or (m_.startswith("spec") and "/global" not in m_) or "|M100|" in m_:
            continue
        x = re.search(r"wd(\d+)md(\d+)", m_)
        h_ = re.search(r"\|h(\d+)", m_)
        wd, md, hd = (int(x[1]), int(x[2]), None) if x else (32, 12, int(h_[1]) if h_ else 256)
        files = next(f for k, f in nfiles.items() if (k[0] == "fno" and m_.startswith("fno") and k[5:] == (wd, md)) or
                     (k[0] == "spec" and m_.startswith("spec") and k[1:5] == ("field", "global", 64, hd)))
        c = N[timing_name(m_)]
        t, dev_ = minutes_of(files)
        kind = "fno" if m_.startswith("fno") else "spec"
        learned_nl[m_] = (c, t, dev_)
        if kind == "fno":
            fno_sizes.append(((2, wd, md), fno_size_row("Finite strain", wd, md, v["val"][0], *v["test"][:2], c, t,
                                                        m_ == NL["fno_selected"])))
        derived[f"finite strain {m_}{' <- chosen' if m_ == NL[kind + '_selected'] else ''}"] = (
            f"val {100 * v['val'][0]:.2f}, test {100 * v['test'][0]:.2f} +- {100 * v['test'][1]:.2f} %, "
            f"{ms(c['single_query_ms'])} / {ms(c['batched_ms_per_sample'])} ms, {param_mb(c['n_params'], kind):.1f} MB, "
            f"{t:.0f} min {dev_}, break-even {ben(60 * t, c['single_query_ms'])}")
    rows += [r for _, r in sorted(fno_sizes)]
    # both ends of the size search are listed: the first size tried and the one chosen on validation
    size_ = lambda m_: (lambda x, h_: f"width {x[1]}, {x[2]} modes" if x else
                        "width 32, 12 modes" if m_.startswith("fno") else f"width {int(h_[1]) if h_ else 256:,}".replace(",", "{,}"))(
                            re.search(r"wd(\d+)md(\d+)", m_), re.search(r"\|h(\d+)", m_))
    for lab, first, m_ in (("FNO", "fno|rel", NL["fno_selected"]),
                           ("Spectral DeepONet, $M{=}64$", "spec|field/global", NL["spec_selected"])):
        for k in dict.fromkeys((first, m_)):
            c, t, dev_ = learned_nl[k]
            rows.append(f"{lab}, {size_(k)} & {pm(*NL[k]['test'][:2])} & {ms(c['single_query_ms'])} & "
                        f"{ms(c['batched_ms_per_sample'])} & {t:.0f}\\,min {dev_} & {ben(60 * t, c['single_query_ms'])} \\\\")
        lab = lab.replace(",", " ")
        for r in (32, 48):
            d_ = NL["paired"][f"{m_}|seedmean_vs_pod_r{r}"]
            f_ = lambda x: f"{100 * x:.2f}"
            pc = 100 * d_["frac_a_better"]
            rows.append(f"{lab.split()[0]}, against $r={r}$ & ${f_(d_['mean_diff'])}$ [${f_(d_['ci95'][0])}$, ${f_(d_['ci95'][1])}$] & "
                        f"${f_(d_['median_diff'])}$ & ${f_(d_['quantiles']['5'])}$ to ${f_(d_['quantiles']['95'])}$ & "
                        f"${pc:.{0 if pc >= 2 else 1}f}\\%$ \\\\")
    for m_ in ("newton_fem", "pod_galerkin_r32", "pod_deim_r32_m256"):
        derived[f"increments {m_}"] = {n: ms(C[f"{m_}|n0={n}"]) for n in (1, 2, 3, 6)}
    derived["finite-strain corpus s"] = f"{corpus:.0f}"
    g = lambda r: C[f"pod_galerkin_r{r}|n0=2"]
    fno, spec = (learned_nl[NL[k]][0]["single_query_ms"] for k in ("fno_selected", "spec_selected"))
    derived["finite-strain ratios"] = (f"r32/spec {g(32) / spec:.0f}, deim/spec {q / spec:.0f}, r48/fno {g(48) / fno:.1f}, "
                                       f"r128/fno {g(128) / fno:.1f}, r128/r32 {g(128) / g(32):.2f}, r32/fno {g(32) / fno:.1f}")

    # ------------------------------------------------------ spread, platforms
    x = np.array([h / o for h, o in other.values()])
    far = sorted(other, key=lambda k: -abs(np.log(other[k][0] / other[k][1] / np.median(x))))[:4]
    derived["here / earlier session on another processor"] = (
        f"{len(x)} costs timed in both: median ratio {np.median(x):.2f}, range {x.min():.2f}-{x.max():.2f}; "
        f"furthest from the median {[(k, round(other[k][0] / other[k][1], 2)) for k in far]}")
    for b in BENCH:
        one = {k: v for k, v in other.items() if k.startswith(b) and "per_sample" not in k and "batched" not in k}
        swaps = [(p, q) for i, p in enumerate(one) for q in list(one)[i + 1:]
                 if (one[p][0] - one[q][0]) * (one[p][1] - one[q][1]) < 0]
        derived[f"{b}: pairs of single-query costs in another order on the other processor"] = (
            f"{len(swaps)} of {len(one) * (len(one) - 1) // 2}: {swaps[:6]}")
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
            **{t: ((lrn[t]["reference_layout"] or {"single": lrn[t]["single_query_ms"]})["single"], xl(t)) for t in lrn if any(k.split("|")[0] == t for k in X["learned"])},
            **{f"FEM {r['res'] - 1}": (fem[r["res"] - 1]["amortized_ms"], r["amortized_ms"]) for r in X["fem"]}}
    here, there = (sorted(pair, key=lambda k: pair[k][i]) for i in (0, 1))
    derived["Xeon check"] = (f"same order: {here == there}; Xeon / here "
                             f"{min(x / h for h, x in pair.values()):.2f}-{max(x / h for h, x in pair.values()):.2f}")
    if here != there:
        derived["Xeon order"], derived["order here"] = there, here

    derived["cost here at 2 threads / cluster Xeon at 4 threads, FNOs in the reference layout"] = {k: f"{h:.3g} / {x:.3g}" for k, (h, x) in pair.items()}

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
