#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_lists.py

Job lists for moving the rest of the R2 work from the RIT cluster to the
OSPool (run from the code directory):

  * every run of the cluster run lists whose result file is not yet in
    results_revision/r2/<folder>/, with data paths rewritten to the bare file
    names the OSPool jobs receive;
  * one retraining per architecture that the timing tables report (the trained
    checkpoints stayed on the RIT cluster), into results/timing_ckpt/<bench>/,
    unless its result is already in results_revision/r2/timing_ckpt/<bench>/;
  * the timing jobs, each benchmark replicated on REPS execution points.

Writes, next to this script: jobs.txt (full command lines), list_cpu.txt and
list_gpu.txt (queue lists: tag, result folder, data file), timing_list.txt and
ckpts_<bench>.json, and code.tar.gz (every module of the code directory under code/).

    python cluster/ospool/make_lists.py
"""
import json, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent.parent
RES = CODE / "results_revision" / "r2"
REPS = 5
DATA = {"/data_rough/hetero_field.npz": "hetero_rough.npz", "/data/hetero_field.npz": "hetero_smooth.npz",
        "/data_nonlinear/nonlinear.npz": "nonlinear.npz", "/data/forcing_bumps_v2.npz": "forcing_bumps_v2.npz",
        "/data/forcing_patch_v2.npz": "forcing_patch_v2.npz"}
SCRIPT = {"hetero": "r2_hetero.py", "nonlinear": "r2_nonlinear.py", "forcing": "r2_linear.py",
          "nsize": "r2_linear.py", "linear": "r2_linear.py", "nusweep": "r2_linear.py", "ood": "r2_linear.py",
          "r1mech": "r2_linear.py"}
FOLDER = {"r2_linear": "linear", "r2w2_linear": "linear", "r2w3_linear": "linear", "r2w5_linear": "linear",
          "r2_hetero": "hetero", "r2w2_hetero": "hetero", "r2w3_hetero": "hetero", "r2w7_hetero": "hetero",
          "r2_nonlinear": "nonlinear", "r2w2_nonlinear": "nonlinear", "r2w3_nonlinear": "nonlinear",
          "r2w4_forcing": "forcing", "r2w8_forcing": "forcing", "r2w9_forcing": "forcing", "r2w4_nusweep": "nusweep", "r2w6_nusweep": "nusweep", "r2w4_ood": "ood",
          "r2w4_nsize": "nsize", "r2w7_nsize": "nsize", "r2w10_nsize": "nsize", "r2w10_hetero": "hetero", "r2w11_hetero": "hetero", "r2w11_nonlinear": "nonlinear", "r2w12_hetero": "hetero",
          "r2w12_nonlinear": "nonlinear", "r2w12_linear": "linear", "r2w5_r1mech": "r1mech"}
GPU_MODELS = {"fno"}

# retraining for timing: (bench, key in the timing tables, script, model loss M w lr seed, extra)
RETRAIN = [
    ("linear", "plain_M16", "r2_linear.py", "plain field 16 0 1e-3 42", "--norm none"),
    ("linear", "plain_M64", "r2_linear.py", "plain field 64 0 1e-3 42", "--norm none"),
    ("linear", "fno", "r2_linear.py", "fno rel 16 0.001 1e-3 42", ""),
    ("linear", "fno_matched", "r2_linear.py", "fno rel 16 0.01 1e-3 42", "--fno_width 9 --fno_modes 14"),
    ("smooth", "fno", "r2_hetero.py", "fno rel 16 30 1e-3 42", "--data hetero_smooth.npz"),
    ("smooth", "spec_M16", "r2_hetero.py", "spec field 16 0 1e-3 42", "--data hetero_smooth.npz --norm none"),
    ("smooth", "spec_M32", "r2_hetero.py", "spec field 32 0.01 1e-3 42", "--data hetero_smooth.npz --norm none"),
    ("smooth", "spec_M64", "r2_hetero.py", "spec field 64 0.01 1e-3 42", "--data hetero_smooth.npz --norm none"),
    ("smooth", "spec_M100", "r2_hetero.py", "spec field 100 0 1e-3 42", "--data hetero_smooth.npz --norm none"),
    ("smooth", "cnn_M32", "r2_hetero.py", "cnn field 32 0 1e-3 42", "--data hetero_smooth.npz --norm none"),
    ("smooth", "anchored_M16", "r2_hetero.py", "anchored field 16 0 1e-3 42", "--data hetero_smooth.npz --norm none"),
    ("rough", "fno", "r2_hetero.py", "fno rel 16 1 1e-3 42", "--data hetero_rough.npz"),
    ("rough", "spec_M64", "r2_hetero.py", "spec field 64 0 1e-3 42", "--data hetero_rough.npz --hidden 256 --norm none"),
    ("rough", "spec_M100", "r2_hetero.py", "spec field 100 0 1e-3 42", "--data hetero_rough.npz --hidden 256 --norm none"),
    ("rough", "cnn_M64", "r2_hetero.py", "cnn field 64 0 1e-3 42", "--data hetero_rough.npz --hidden 256 --norm none"),
    ("nonlinear", "fno", "r2_nonlinear.py", "fno rel 64 0 1e-3 111", "--data nonlinear.npz"),
    ("nonlinear", "spec", "r2_nonlinear.py", "spec field 64 0 1e-3 111", "--data nonlinear.npz --norm global"),
]
BENCH_DATA = {"linear": "NONE", "smooth": "hetero_smooth.npz", "rough": "hetero_rough.npz", "nonlinear": "nonlinear.npz"}


def localize(extra):
    for k, v in DATA.items():
        extra = extra.replace("/shared/rc/whiskers/JK/cmame_pideeponet" + k, v)
    return extra


def datafile(extra):
    toks = extra.split()
    return toks[toks.index("--data") + 1] if "--data" in toks else "NONE"


def finished(path, extra):
    """True if the result exists and was not cut off by a smaller epoch cap than this run asks for."""
    if not path.exists():
        return False
    toks = extra.split()
    if "--max_epochs" not in toks:
        return True
    rec = json.loads(path.read_text())
    return rec["stop_reason"] != "max_epochs" or rec["epochs_run"] >= int(toks[toks.index("--max_epochs") + 1])


def main():
    jobs, lists = [], {"cpu": [], "gpu": []}
    ckpts = {b: {} for b in BENCH_DATA}
    for bench, key, script, args, extra in RETRAIN:      # first: the timing jobs wait for these
        tag = f"tr_{bench}_{key}"
        ckpts[bench][f"{key}|s0"] = f"{tag}.pt"
        if (RES / "timing_ckpt" / bench / f"{tag}.json").exists():
            continue
        jobs.append(f"{tag} {script} {args} {extra}".rstrip())
        lists["gpu" if args.split()[0] in GPU_MODELS else "cpu"].append(f"{tag}, timing_ckpt/{bench}, {datafile(extra)}")
    for f in sorted((CODE / "cluster").glob("r2*_*_*.txt")):
        stem = f.stem.rsplit("_", 1)[0]
        if stem not in FOLDER:
            continue
        folder = FOLDER[stem]
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            tok = line.split()
            extra = localize(" ".join(tok[7:]))
            if finished(RES / folder / f"{tok[0]}.json", extra):
                continue
            jobs.append(f"{tok[0]} {SCRIPT[folder]} {' '.join(tok[1:7])} {extra}".rstrip())
            lists["gpu" if tok[1] in GPU_MODELS else "cpu"].append(f"{tok[0]}, {folder}, {datafile(extra)}")
    (HERE / "jobs.txt").write_text("\n".join(jobs) + "\n")
    for k, v in lists.items():
        (HERE / f"list_{k}.txt").write_text("\n".join(v) + "\n")
    for b, d in ckpts.items():
        (HERE / f"ckpts_{b}.json").write_text(json.dumps(d, indent=1) + "\n")
    (HERE / "timing_list.txt").write_text(
        "\n".join(f"{b}, {r}, {d}" for b, d in BENCH_DATA.items() for r in range(1, REPS + 1)) + "\n")
    with tarfile.open(HERE / "code.tar.gz", "w:gz") as t:
        for py in sorted(CODE.glob("*.py")):
            t.add(py, arcname=f"code/{py.name}")
    print(f"{len(jobs)} runs: {len(lists['cpu'])} CPU, {len(lists['gpu'])} GPU; "
          f"{REPS * len(BENCH_DATA)} timing jobs")


if __name__ == "__main__":
    main()
