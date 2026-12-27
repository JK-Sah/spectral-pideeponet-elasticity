#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_collect.py

Turn the R2 run files into the numbers the revised paper and letter quote.

  * residual weight per model configuration: the grid value with the lowest
    mean validation error over the seeds (edge optima are flagged, as in R1);
  * test error at that weight: mean and standard deviation over seeds, with
    selected epochs, stop reasons, subnormal fractions and boundary error;
  * referee comment 2: plain branch, field loss vs standardized-coefficient
    loss, with and without the residual;
  * referee comment 3: anchored branch -- how often epoch 0 (the closed form)
    is the selected checkpoint, at each learning rate; heterogeneous
    least-squares initialization error; cosine-mode and CNN-encoder variants;
  * referee comment 4: paired comparison of the learned operators and
    POD-Galerkin on the 397 common finite-strain test cases (per-case
    differences, win fractions, bootstrap 95 % interval of the mean difference);
  * the Darcy validation of the FNO.

    python r2_collect.py --runs results_revision/r2 --out results_revision/r2/summary.json
"""
import argparse, json, glob, re
from collections import defaultdict
from pathlib import Path
import numpy as np


def load(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        try:
            r = json.loads(Path(p).read_text()); r["_file"] = Path(p).name; out.append(r)
        except Exception:
            pass
    return out


def nrm(a):
    """Suffix for the branch scaling; the per-feature default carries none."""
    n = a.get("norm", "feature")
    return "" if n == "feature" else f"/{n}"


def ms(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs)), len(xs)) if xs else (None, None, 0)


def select(groups, val_key, test_fn):
    """groups: {config: {w: [runs]}} -> per config, the weight with the lowest
    mean validation error and the test statistics there."""
    res = {}
    for cfg, by_w in sorted(groups.items()):
        ws = sorted(by_w, key=float)
        vals = {w: ms([r[val_key] for r in by_w[w]])[0] for w in ws}
        w_star = min(ws, key=lambda w: vals[w] if vals[w] is not None else 9e9)
        runs = by_w[w_star]
        t = ms([test_fn(r) for r in runs])
        res[cfg] = dict(w_star=float(w_star), edge=(w_star == ws[-1] and len(ws) > 1), val_star=vals[w_star],
                        val_by_w={str(w): vals[w] for w in ws},
                        test_by_w={str(w): ms([test_fn(r) for r in by_w[w]])[0] for w in ws},
                        test_mean=t[0], test_std=t[1], n_seeds=t[2],
                        per_seed=[test_fn(r) for r in runs],
                        selected_epochs=[r.get("selected_epoch") for r in runs],
                        epochs_run=[r.get("epochs_run") for r in runs],
                        stop=[r.get("stop_reason") for r in runs],
                        subnormal=[r.get("subnormal_fraction") for r in runs],
                        files=[r["_file"] for r in runs],
                        files_by_w={str(w): [r["_file"] for r in by_w[w]] for w in ws})
    return res


def linear(d):
    runs = load(f"{d}/linear/*.json")
    g = defaultdict(lambda: defaultdict(list)); lrs = defaultdict(list)
    for r in runs:
        a = r["args"]
        key = (f"{a['model']}|{a['loss']}{nrm(a)}|M{a['trunk']}"
               + (f"|wd{a['fno_width']}md{a['fno_modes']}" if a["model"] == "fno" else
                  "" if a["hidden"] == 192 else f"|h{a['hidden']}"))
        if a["model"] == "anchored" and float(a["lr"]) != 1e-3:
            lrs[f"anchored|lr{a['lr']}|M{a['trunk']}"].append(r); continue
        g[key][a["w_pde"]].append(r)
    sel = select(g, "val_error", lambda r: r["test"]["disp_l2"])
    for cfg, s in sel.items():          # extra metrics at the selected weight
        rs = g[cfg][s["w_star"]] if s["w_star"] in g[cfg] else g[cfg][[w for w in g[cfg] if float(w) == s["w_star"]][0]]
        for k in ("strain_l2", "stress_l2", "energy_err", "pde_mse", "boundary_violation"):
            s[k] = ms([r["test"].get(k) for r in rs])[0]
        s["n_params"] = rs[0].get("n_params")
    anch = {}
    for k, rs in lrs.items():
        anch[k] = dict(test=ms([r["test"]["disp_l2"] for r in rs]),
                       selected_epochs=[r["selected_epoch"] for r in rs],
                       epoch0_selected=sum(r["selected_epoch"] == 0 for r in rs), n=len(rs))
    for cfg, s in sel.items():
        if cfg.startswith("anchored"):
            s["epoch0_selected"] = sum(e == 0 for e in s["selected_epochs"])
    # referee comment 2: plain branch, data loss x residual, at each trunk size
    abl = {}
    for cfg, s in sel.items():
        if cfg.startswith("plain|"):
            _, loss, M, *wide = cfg.split("|")
            if wide:
                continue
            abl.setdefault(M, {})[loss] = dict(no_residual=s["test_by_w"].get("0.0"),
                                               residual_selected=s["test_mean"], w_star=s["w_star"])
    return dict(selection=sel, best=best_loss(sel), size=best_size(sel), ablation_plain=abl, anchored_lr=anch, n_runs=len(runs))


def side(d, folder, prefix):
    """A side experiment of the manufactured family (r2_linear.py runs in their own
    folder): residual weight, data loss and branch scaling selected on validation
    per configuration, as for the canonical runs; closed-form rows kept apart."""
    runs = load(f"{d}/{folder}/*.json")
    g = defaultdict(lambda: defaultdict(list)); cf = {}
    for r in runs:
        a = r["args"]
        if a["model"] == "closed_form":
            cf[prefix(a)] = dict(r["test"], val_error=r["val_error"]); continue
        key = f"{prefix(a)}|{a['model']}|{a['loss']}{nrm(a)}|M{a['trunk']}" + (
            f"|wd{a['fno_width']}md{a['fno_modes']}" if a["model"] == "fno" else "")
        g[key][a["w_pde"]].append(r)
    sel = select(g, "val_error", lambda r: r["test"]["disp_l2"])
    for cfg, s in sel.items():
        rs = [r for w, rr in g[cfg].items() if float(w) == s["w_star"] for r in rr]
        for k in ("strain_l2", "stress_l2", "energy_err", "pde_mse"):
            s[k] = ms([r["test"].get(k) for r in rs])[0]
        s["epoch0_selected"] = sum(r["selected_epoch"] == 0 for r in rs)
    return dict(selection=sel, best=best_loss(sel), closed_form=cf, n_runs=len(runs))


def best_size(sel):
    """Treat the network size as a hyperparameter too: among configurations that
    differ only in FNO width and modes or in branch width, keep the lowest
    validation error, each at its own selected residual weight.
    Returns {configuration at the first size tried: configuration chosen}."""
    groups = defaultdict(list)
    for cfg in sel:
        groups[re.sub(r"\|(wd\d+md\d+|h\d+)$", "", cfg)].append(cfg)
    return {b: min(c, key=lambda k: sel[k]["val_star"]) for b, c in groups.items() if len(c) > 1}


def best_loss(sel):
    """Treat the data loss and the branch scaling as hyperparameters: among
    configurations that differ only in these, keep the one with the lowest
    validation error at its selected residual weight."""
    groups = defaultdict(list)
    for cfg, s in sel.items():
        parts = cfg.split("|")
        is_loss = lambda x: x.split("/")[0] in ("field", "coef_std", "rel")
        loss = [x for x in parts if is_loss(x)]
        base = "|".join(x for x in parts if not is_loss(x))
        groups[base].append((s["val_star"], loss[0] if loss else "", cfg))
    out = {}
    for base, cands in groups.items():
        v, loss, cfg = min(cands)
        s = sel[cfg]
        out[base] = dict(loss=loss, cfg=cfg, w_star=s["w_star"], val=v, test_mean=s["test_mean"],
                         test_std=s["test_std"], n_seeds=s["n_seeds"],
                         alternatives={c: sel[c]["test_mean"] for _, _, c in cands})
    return out


def hetero(d):
    runs = load(f"{d}/hetero/*.json")
    g = defaultdict(lambda: defaultdict(list))
    for r in runs:
        a = r["args"]; field = "rough" if "rough" in a["data"] else "smooth"
        wide = "" if a["hidden"] == (256 if field == "rough" else 192) else f"|h{a['hidden']}"
        key = (f"{field}|{a['model']}|{a['loss']}{nrm(a)}|M{a['trunk']}|P{a['cos_modes']}{wide}" if a["model"] != "fno"
               else f"{field}|fno" + ("" if (a["fno_width"], a["fno_modes"]) == (32, 12)
                                      else f"|wd{a['fno_width']}md{a['fno_modes']}"))
        g[key][a["w_pde"]].append(r)
    sel = select(g, "val_error", lambda r: r["test"]["rel_l2_u"])
    for cfg, s in sel.items():
        rs = [r for w, rr in g[cfg].items() if float(w) == s["w_star"] for r in rr]
        if "anchored" in cfg:
            s["ls_init_test"] = ms([r.get("ls_init_test_error") for r in rs])
            s["ls_init_val"] = ms([r.get("init_val_error") for r in rs])
            s["epoch0_selected"] = sum(r["selected_epoch"] == 0 for r in rs)
        for k in ("rel_l2_strain", "rel_l2_stress", "rel_energy", "residual_mse"):
            s[k] = ms([r["test"].get(k) for r in rs])[0]
        s["n_params"] = rs[0].get("n_params")
    return dict(selection=sel, best=best_loss(sel), size=best_size(sel), n_runs=len(runs))


def paired(e_a, e_b, n_boot=10000, seed=0):
    """Paired comparison over cases where both converged: d = e_a - e_b."""
    a, b = np.array(e_a, dtype=float), np.array(e_b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    dlt = a[ok] - b[ok]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(dlt, dlt.size).mean() for _ in range(n_boot)])
    return dict(n=int(ok.sum()), mean_diff=float(dlt.mean()), median_diff=float(np.median(dlt)),
                ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                frac_a_better=float(np.mean(dlt < 0)), frac_b_better=float(np.mean(dlt > 0)),
                quantiles={str(q): float(np.percentile(dlt, q)) for q in (5, 25, 50, 75, 95)})


def nonlinear(d):
    runs = load(f"{d}/nonlinear/nl_*.json")
    by = defaultdict(list)
    for r in runs:
        a = r["args"]                        # models of another size than the first one tried get their own key
        size = (("" if (a["fno_width"], a["fno_modes"]) == (32, 12) else f"|wd{a['fno_width']}md{a['fno_modes']}")
                if a["model"] == "fno" else
                ("" if (a["trunk"], a["hidden"]) == (64, 256) else f"|M{a['trunk']}|h{a['hidden']}"))
        by[f"{a['model']}|{a['loss']}{nrm(a)}{size}"].append(r)
    out = {m: dict(test=ms([r["test_error"] for r in rs]), val=ms([r["val_error"] for r in rs]),
                   per_seed=[r["test_error"] for r in rs], n_params=rs[0].get("n_params"),
                   selected_epochs=[r["selected_epoch"] for r in rs], stop=[r["stop_reason"] for r in rs])
           for m, rs in by.items()}
    # the data loss of the spectral model is chosen on validation
    spec = [k for k in by if k.startswith("spec|")]
    if spec:
        out["spec_selected"] = min(spec, key=lambda k: out[k]["val"][0])
    fno = [k for k in by if k.startswith("fno|")]
    if fno:                                  # and so is the size of either model
        out["fno_selected"] = min(fno, key=lambda k: out[k]["val"][0])

    def rank_rows(rows):
        return [dict(r=x["r"], val=x["val"]["err_mean"], test=x["test"]["err_mean"],
                     test_div=x["test"]["n_diverged"], no_restart=x["test"]["converged_without_restart"],
                     increments_used=x["test"]["increments_used"], newton=x["test"]["newton_iters_mean"],
                     ms=x["time"]["median_ms"]) for x in rows]

    cl, clb = Path(f"{d}/nonlinear/classical_r2.json"), Path(f"{d}/nonlinear/classical_r2b.json")
    if cl.exists():
        c = json.loads(cl.read_text())
        sweeps = {str(c["args"].get("sweep_n0", [6])[0]): c["rank_sweep"]}
        inc_src = c
        if clb.exists():                     # follow-up: rank sweep from 2 and 3 increments, and the
            cb = json.loads(clb.read_text())  # increment study with restarts that always end at 24
            sweeps.update(cb["rank_sweep_by_n0"]); inc_src = cb
        out["classical"] = dict(n_snapshots=c["pod"]["n_snapshots"], pod_energy=c["pod"]["energy"],
                                rank_sweep_by_n0={n0: rank_rows(rows) for n0, rows in sorted(sweeps.items())},
                                increments={k: {n0: dict(err=v["test"]["err_mean"], div=v["test"]["n_diverged"],
                                                         diverged_cases=[i for i, e in enumerate(v["test"]["per_case"])
                                                                         if e is None],
                                                         no_restart=v["test"]["converged_without_restart"],
                                                         increments_used=v["test"]["increments_used"],
                                                         newton=v["test"]["newton_iters_mean"],
                                                         ms=v["time"]["median_ms"]) for n0, v in d_.items()}
                                            for k, d_ in inc_src["load_increments"].items()})
        pod = {x["r"]: [np.nan if e is None else e for e in x["test"]["per_case"]] for x in c["rank_sweep"]}
        pairs = {}
        for m, rs in by.items():
            per_case_mean = np.mean([r["per_case_test_error"] for r in rs], 0)
            for r_ in sorted(pod):
                pairs[f"{m}|seedmean_vs_pod_r{r_}"] = paired(per_case_mean, pod[r_])
            for r in rs:
                for r_ in (32, 48):
                    pairs[f"{m}|s{r['args']['seed']}_vs_pod_r{r_}"] = paired(r["per_case_test_error"], pod.get(r_, []))
        out["paired"] = pairs
    return out


def darcy(d):
    return {Path(r["_file"]).stem: dict(final_test=r["final_test_rel_l2"], published=r["published"],
                                        n_params=r["n_params"], minutes=r["minutes"])
            for r in load(f"{d}/darcy/*.json")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results_revision/r2")
    ap.add_argument("--out", default="results_revision/r2/summary.json")
    a = ap.parse_args()
    S = dict(linear=linear(a.runs), hetero=hetero(a.runs), nonlinear=nonlinear(a.runs), darcy=darcy(a.runs),
             forcing=side(a.runs, "forcing", lambda a: Path(a["data"]).stem.split("_")[1]),
             nusweep=side(a.runs, "nusweep", lambda a: f"nu{a['nu']}"),
             ood=side(a.runs, "ood", lambda a: "K16"),
             nsize=side(a.runs, "nsize", lambda a: f"n{a['n_train']}"),
             r1mech=side(a.runs, "r1mech", lambda a: f"wd{a['weight_decay']}"))
    Path(a.out).write_text(json.dumps(S, indent=1))
    for part in ("linear", "hetero"):
        print(f"== {part} ({S[part]['n_runs']} runs)")
        for cfg, s in S[part]["selection"].items():
            print(f"  {cfg:40s} w*={s['w_star']:<6g}{' EDGE' if s['edge'] else '':5s} test "
                  f"{s['test_mean'] if s['test_mean'] is None else round(s['test_mean'], 5)} +/- "
                  f"{s['test_std'] if s['test_std'] is None else round(s['test_std'], 5)} (n={s['n_seeds']}) "
                  f"ep*={s['selected_epochs']}")
    for k, v in S["linear"]["anchored_lr"].items():
        print(f"  {k}: test {v['test']} epoch0 selected {v['epoch0_selected']}/{v['n']}")
    print("== nonlinear", {k: v.get("test") for k, v in S["nonlinear"].items() if isinstance(v, dict)
                            and k not in ("classical", "paired")}, "spec selected:", S["nonlinear"].get("spec_selected"))
    for part in ("linear", "hetero"):
        print(f"== {part}: data loss chosen on validation")
        for base, b in S[part]["best"].items():
            print(f"  {base:34s} {b['loss']:9s} w*={b['w_star']:<6g} test {b['test_mean']:.5f} +/- {b['test_std']:.5f}")
    print("== M2 ablation (plain branch):", json.dumps(S["linear"]["ablation_plain"]))
    for part in ("forcing", "nusweep", "ood", "nsize", "r1mech"):
        print(f"== {part} ({S[part]['n_runs']} runs); closed form:",
              {k: round(v["disp_l2"], 7) for k, v in S[part]["closed_form"].items()})
        for cfg, s in S[part]["selection"].items():
            print(f"  {cfg:44s} w*={s['w_star']:<6g}{' EDGE' if s['edge'] else '':5s} test "
                  f"{100 * s['test_mean']:.3f} +/- {100 * s['test_std']:.3f} % (n={s['n_seeds']}) "
                  f"by w {({w: round(100 * v, 3) for w, v in s['test_by_w'].items()})}")
    print("== darcy", S["darcy"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
