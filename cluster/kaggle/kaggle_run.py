#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kaggle_run.py

Runs the remaining R2 jobs in a Kaggle notebook session.  The private dataset
that holds this file also holds code.tar.gz, jobs.txt, list_cpu.txt,
list_gpu.txt, ckpts_<bench>.json and the data files (see README.md).

  1. builds a Python 3.9 environment pinned to the versions of the earlier R2
     runs (NumPy 2.0.2, SciPy 1.13.1, PyTorch 2.8.0) in /kaggle/temp, once per
     session;
  2. runs jobs from the chosen queue, skipping every job whose result already
     exists in /kaggle/working/results or in an attached earlier output, and
     stops starting new ones when the time budget is used;
  3. leaves results in /kaggle/working/results/<folder>/ (JSON) and
     .../ckpt/ (checkpoints), which "Save Version" keeps.

Notebook cells (one line each):
    !python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --queue cpu --hours 10
    !python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --queue gpu --parallel 2 --hours 10
    !python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --gen bumps patch
    !python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --timing smooth --reps 1
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("R2_WORK", "/kaggle/working"))
TMP = Path(os.environ.get("R2_TMP", "/kaggle/temp"))
INPUT = Path(os.environ.get("R2_INPUT", "/kaggle/input"))
PINS = "numpy==2.0.2 scipy==1.13.1 pandas==2.2.3 matplotlib==3.9.4"
# Kaggle sets a Jupyter-only matplotlib backend that the pinned
# environment does not have.
os.environ["MPLBACKEND"] = "Agg"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def has_gpu():
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        "nvidia-smi -L", shell=True, capture_output=True).returncode == 0


def environment(python):
    """Pinned interpreter, built once per session."""
    if python:
        return python
    env = TMP / "r2env"
    py = env / "bin" / "python"
    if not py.exists():
        sh("pip install -q uv")
        sh(f"uv venv -q -p 3.9 {env}")
        sh(f"uv pip install -q --python {py} {PINS}")
        idx = "cu126" if has_gpu() else "cpu"
        sh(f"uv pip install -q --python {py} torch==2.8.0 --index-url https://download.pytorch.org/whl/{idx}")
    sh(f'{py} -c "import sys, numpy, scipy, torch; print(sys.version.split()[0], numpy.__version__, '
       f'scipy.__version__, torch.__version__, torch.cuda.device_count(), \'GPU(s)\')"')
    return str(py)


def code_dir():
    """The R2 code under /kaggle/temp/r2/code.  Kaggle unpacks an uploaded
    code.tar.gz into a folder (HERE/code/code), so take that copy when the
    archive itself is not there."""
    d = TMP / "r2"
    if not (d / "code").exists():
        d.mkdir(parents=True, exist_ok=True)
        if (HERE / "code.tar.gz").exists():
            with tarfile.open(HERE / "code.tar.gz") as t:
                t.extractall(d)
        else:
            src = next(q.parent for q in HERE.glob("**/r2_linear.py"))
            shutil.copytree(src, d / "code")
    return d


def find_data(name):
    """A data file from this dataset, another attached dataset, or this session's
    output.  Files too large for one upload are stored as name.partNN pieces and
    are joined in /kaggle/temp, then checked against data.md5."""
    for p in [HERE / name, WORK / "data" / name, TMP / "data" / name,
              *INPUT.glob(f"**/data/{name}"), *INPUT.glob(f"**/{name}")]:
        if p.exists():
            return p
    parts = sorted(HERE.glob(f"{name}.part*"))
    if parts:
        out = TMP / "data" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            for q in parts:
                f.write(q.read_bytes())
        want = dict(l.split()[::-1] for l in (HERE / "data.md5").read_text().splitlines() if l.strip())
        got = hashlib.md5(out.read_bytes()).hexdigest()
        if want.get(name) != got:
            raise RuntimeError(f"{name}: checksum {got} does not match data.md5")
        return out
    raise FileNotFoundError(name)


def done(folder, tag):
    """Result already here, or in an attached earlier output (then copied over)."""
    here = WORK / "results" / folder / f"{tag}.json"
    if here.exists():
        return True
    for p in INPUT.glob(f"**/results/{folder}/{tag}.json"):   # Kaggle mounts inputs at varying depths
        here.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(p, here)
        ck = p.parent / "ckpt" / f"{tag}.pt"
        if ck.exists():
            (here.parent / "ckpt").mkdir(exist_ok=True)
            shutil.copy(ck, here.parent / "ckpt" / ck.name)
        return True
    return False


def start(py, base, line, folder, slot, threads, gpu):
    tag, script, model, loss, M, w, lr, seed, *extra = line.split()
    run = base / "runs" / tag
    run.mkdir(parents=True, exist_ok=True)
    if "--data" in extra:
        i = extra.index("--data") + 1
        extra[i] = str(find_data(extra[i]))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads))
    if gpu:
        env["CUDA_VISIBLE_DEVICES"] = str(slot)
    cmd = [py, str(base / "code" / script), "--model", model, "--loss", loss, "--trunk", M, "--w_pde", w,
           "--lr", lr, "--seed", seed, *extra, "--device", "cuda" if gpu else "cpu",
           "--ckpt", f"{tag}.pt", "--out", f"{tag}.json"]
    log = open(run / "log.txt", "w")
    print(f"[start] {tag} slot {slot}", flush=True)
    return dict(tag=tag, folder=folder, run=run, t0=time.time(), slot=slot,
                proc=subprocess.Popen(cmd, cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT))


def finish(job):
    out = WORK / "results" / job["folder"]
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    ok = job["proc"].returncode == 0 and (job["run"] / f"{job['tag']}.json").exists()
    if ok:
        shutil.copy(job["run"] / f"{job['tag']}.json", out)
        if (job["run"] / f"{job['tag']}.pt").exists():
            shutil.copy(job["run"] / f"{job['tag']}.pt", out / "ckpt")
    else:
        (WORK / "failed").mkdir(exist_ok=True)
        shutil.copy(job["run"] / "log.txt", WORK / "failed" / f"{job['tag']}.log")
    print(f"[{'done' if ok else 'FAILED'}] {job['tag']} ({(time.time() - job['t0']) / 60:.1f} min)", flush=True)


def run_queue(a, py, base):
    jobs = {l.split()[0]: l for l in (HERE / "jobs.txt").read_text().splitlines() if l.strip()}
    todo = []
    for l in (HERE / f"list_{a.queue}.txt").read_text().splitlines():
        if l.strip():
            tag, folder, _ = [x.strip() for x in l.split(",")]
            if re.search(a.match, tag) and not done(folder, tag):
                todo.append((tag, folder))
    print(f"{len(todo)} {a.queue} jobs to run", flush=True)
    gpu = a.queue == "gpu" and has_gpu()
    deadline = time.time() + 3600 * a.hours
    threads = max(1, (os.cpu_count() or 4) // a.parallel)
    running = []
    while (todo and time.time() < deadline) or running:
        busy = {j["slot"] for j in running}
        free = [k for k in range(a.parallel) if k not in busy]
        while todo and free and time.time() < deadline:
            tag, folder = todo.pop(0)
            running.append(start(py, base, jobs[tag], folder, free.pop(0), threads, gpu))
        time.sleep(20)
        for j in list(running):
            if j["proc"].poll() is not None:
                finish(j)
                running.remove(j)
    print(f"left for a later session: {len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", choices=["cpu", "gpu"])
    ap.add_argument("--parallel", type=int, default=1, help="jobs at a time (2 on a two-GPU session)")
    ap.add_argument("--hours", type=float, default=10.0, help="stop starting new jobs after this")
    ap.add_argument("--match", default="", help="run only jobs whose tag matches this regular expression, "
                                                "to split a queue between sessions")
    ap.add_argument("--gen", nargs="*", help="regenerate forcing families (bumps, patch)")
    ap.add_argument("--timing", help="time one benchmark: linear, smooth, rough or nonlinear")
    ap.add_argument("--sizes", action="store_true", help="time every model size on all benchmarks (--reps passes)")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2,
                    help="threads for --timing: the physical cores (a Kaggle CPU session has 4 vCPUs on 2 cores, "
                         "and 4 threads slow the dense reduced-order algebra several times over)")
    ap.add_argument("--python", default="", help="use this interpreter instead of building one (tests)")
    a = ap.parse_args()
    py = environment(a.python)
    base = code_dir()
    if a.gen:
        (WORK / "data").mkdir(parents=True, exist_ok=True)
        for kind in a.gen:
            sh(f"cd {base} && OMP_NUM_THREADS={os.cpu_count()} {py} code/gen_forcing_v2.py --kind {kind} "
               f"--out_dir {WORK / 'data'} --res_out {WORK / 'results' / 'gen'}")
    if a.timing:
        b = a.timing
        ck = json.loads((HERE / f"ckpts_{b}.json").read_text())
        folder = WORK / "results" / f"timing_ckpt/{b}"
        for name in ck.values():
            done(f"timing_ckpt/{b}", name[:-3])
        mapping = {k: str(folder / "ckpt" / v) for k, v in ck.items()}
        (base / f"ckpts_{b}.json").write_text(json.dumps(mapping))
        (WORK / "results" / "timing").mkdir(parents=True, exist_ok=True)
        script = {"linear": "r2_timing_linear.py", "smooth": "r2_timing_hetero.py",
                  "rough": "r2_timing_hetero.py", "nonlinear": "r2_timing_nonlinear.py"}[b]
        data = {"smooth": "hetero_smooth.npz", "rough": "hetero_rough.npz", "nonlinear": "nonlinear.npz"}.get(b)
        extra = f"--data {find_data(data)}" if data else ""
        if b == "nonlinear":
            extra += " --n0 1 2 3 6 --ranks 4 8 16 24 32 48 64 96 128"
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = str(a.threads)      # before NumPy loads its BLAS
        sh(f"lscpu > {WORK / 'results' / 'timing' / 'lscpu.txt'}")
        for r in range(1, a.reps + 1):
            out = WORK / "results" / "timing" / f"timing_{b}_kaggle_{int(time.time())}.json"
            sh(f"cd {base} && {py} code/{script} --ckpts ckpts_{b}.json --threads {a.threads} {extra} --out {out}")
    if a.sizes:                          # every model size, untrained, in interleaved passes over the benchmarks
        dat = {b: find_data(f) for b, f in (("smooth", "hetero_smooth.npz"), ("rough", "hetero_rough.npz"),
                                            ("nonlinear", "nonlinear.npz"))}
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = str(a.threads)
        res = WORK / "results" / "timing_all"
        res.mkdir(parents=True, exist_ok=True)
        sh(f"lscpu > {res / 'lscpu.txt'}")
        sh(f"cd {base} && {py} code/r2_timing_sizes.py --out sizes " + " ".join(f"--{b} {p}" for b, p in dat.items()))
        for r in range(1, a.reps + 1):
            for b, script in (("linear", "linear"), ("smooth", "hetero"), ("rough", "hetero"), ("nonlinear", "nonlinear")):
                extra = f"--data {dat[b]}" if b in dat else ""
                if b == "nonlinear":
                    extra += " --n0 1 2 3 6 --ranks 4 8 16 24 32 48 64 96 128"
                sh(f"cd {base} && {py} code/r2_timing_{script}.py --ckpts sizes/ckpts_{b}.json --threads {a.threads} "
                   f"{extra} --out {res / f'timing_{b}_pass{r}.json'}")
        cpu = next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "?")
        (res / "machine.json").write_text(json.dumps(dict(cpu=cpu, lscpu=(res / "lscpu.txt").read_text())))
    if a.queue:
        run_queue(a, py, base)


if __name__ == "__main__":
    main()
