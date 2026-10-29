#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_select_ckpts.py

Checkpoint lists for the R2 timing and evaluation jobs, from the validation
selection in summary.json (r2_collect.py): for every model the configuration
(data loss, branch scaling, residual weight) chosen on validation, all three
seeds, and the same configuration at w_pde = 0 as its data-only counterpart.
Writes {name|seed: checkpoint path} files for r2_timing_linear.py,
r2_timing_hetero.py and r2_timing_nonlinear.py, and {name: [paths]} for
r2_eval_linear.py.

    python r2_select_ckpts.py --runs results_revision/r2 --out_dir results_revision/r2/ckpts
"""
import argparse, json
from pathlib import Path


def ckpt(runs, part, fname):
    return json.loads((Path(runs) / part / fname).read_text())["args"]["ckpt"]


def pick(S, runs, part, cfg, w=None):
    s = S[part]["selection"][cfg]
    key = str(s["w_star"]) if w is None else str(float(w))
    return [ckpt(runs, part, f) for f in s["files_by_w"][key]]


def best_cfg(S, part, prefix):
    """The validation-best configuration among those whose key starts with prefix."""
    c = {k: v for k, v in S[part]["selection"].items() if k.startswith(prefix)}
    return min(c, key=lambda k: c[k]["val_star"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results_revision/r2")
    ap.add_argument("--out_dir", default="results_revision/r2/ckpts")
    a = ap.parse_args()
    S = json.loads((Path(a.runs) / "summary.json").read_text())
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    flat = lambda d: {f"{k}|s{i}": p for k, ps in d.items() for i, p in enumerate(ps)}

    lin = {}
    for M in (16, 64):
        c = min([k for k in S["linear"]["selection"] if k.startswith("plain|") and k.endswith(f"|M{M}")],
                key=lambda k: S["linear"]["selection"][k]["val_star"])
        lin[f"plain_M{M}"] = pick(S, a.runs, "linear", c)
        if M == 16:
            lin["data_only_M16"] = pick(S, a.runs, "linear", c, 0)
            lin["residual_M16_w1e-2"] = pick(S, a.runs, "linear", c, 0.01)
    lin["fno"] = pick(S, a.runs, "linear", "fno|rel|M16|wd32md12")
    lin["fno_data_only"] = pick(S, a.runs, "linear", "fno|rel|M16|wd32md12", 0)
    lin["fno_matched"] = pick(S, a.runs, "linear", "fno|rel|M16|wd9md14")
    oc = min(S["ood"]["selection"], key=lambda k: S["ood"]["selection"][k]["val_star"])
    lin["ood_M24"] = pick(S, a.runs, "ood", oc)
    lin["ood_M24_w1e-2"] = pick(S, a.runs, "ood", oc, 0.01)
    (out / "linear_eval.json").write_text(json.dumps(lin, indent=1))
    # timing depends on the architecture only: one entry per architecture
    arch = {k: v for k, v in lin.items()
            if k not in ("data_only_M16", "residual_M16_w1e-2", "fno_data_only") and not k.startswith("ood")}
    (out / "linear_timing.json").write_text(json.dumps(flat(arch), indent=1))

    # one entry per ledger row (Table ledgerB and the rough-field figure): cost
    # depends on the architecture only, accuracy is taken from summary.json
    rows = {"smooth": ["spec|field/none|M16|P16", "spec|field/none|M32|P16", "spec|field/none|M64|P16",
                       "spec|field/none|M100|P16", "cnn|field/none|M32|P16", "anchored|field/none|M16|P16"],
            "rough": ["spec|field/none|M64|P16", "spec|field/none|M100|P16", "cnn|field/none|M64|P16"]}
    for field in ("smooth", "rough"):
        h = {"fno": pick(S, a.runs, "hetero", f"{field}|fno"),
             "fno_data_only": pick(S, a.runs, "hetero", f"{field}|fno", 0)}
        for cfg in rows[field]:
            h[cfg.split("|")[0] + "_" + cfg.split("|")[2]] = pick(S, a.runs, "hetero", f"{field}|{cfg}")
        (out / f"{field}_timing.json").write_text(json.dumps(flat(h), indent=1))

    nl_args = [json.loads(p.read_text())["args"] for p in sorted((Path(a.runs) / "nonlinear").glob("nl_*.json"))]
    key = lambda r: f"{r['model']}|{r['loss']}" + ("" if r.get("norm", "feature") == "feature" else f"/{r['norm']}")
    rs = {name: [r["ckpt"] for r in nl_args if key(r) == k]
          for name, k in (("fno", "fno|rel"), ("spec", S["nonlinear"]["spec_selected"]))}
    (out / "nonlinear_timing.json").write_text(json.dumps(flat(rs), indent=1))
    for f in sorted(out.glob("*.json")):
        print(f.name, len(json.loads(f.read_text())))


if __name__ == "__main__":
    main()
