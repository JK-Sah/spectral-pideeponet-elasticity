# Finishing the R2 runs on Kaggle

Same job lists as the OSPool kit (`cluster/ospool/make_lists.py`), run by
`kaggle_run.py` inside a Kaggle notebook.

## Once: a private dataset with code and data

Upload the files of `Revision 2/kaggle_bundle/` (rebuild it with the commands
below) as one **private** Kaggle dataset, e.g. `cmame-r2`:
`kaggle_run.py`, `code.tar.gz`, `jobs.txt`, `list_cpu.txt`, `list_gpu.txt`,
`ckpts_{linear,smooth,rough,nonlinear}.json`, `hetero_smooth.npz`,
`hetero_rough.npz`, `nonlinear.npz` (about 100 MB).

    python cluster/ospool/make_lists.py
    cp cluster/kaggle/kaggle_run.py cluster/ospool/{code.tar.gz,jobs.txt,list_*.txt,ckpts_*.json} ../kaggle_bundle/

## Each session

Attach the dataset (Add Input) and, from the second session on, the output of
the previous version. Settings: Internet on. Then one cell, and **Save
Version → Save & Run All** so the run continues without the browser and its
output is kept:

| Session | Accelerator | Cell |
|---|---|---|
| forcing data (first, minutes) | None | `!python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --gen bumps patch` |
| CPU runs | None | `!python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --queue cpu --parallel 2 --hours 10` |
| GPU runs | GPU T4 x2 | `!python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --queue gpu --parallel 2 --hours 10` |
| timing, every method and size | None | `!python /kaggle/input/datasets/janusah/cmame-r2/kaggle_run.py --sizes --reps 3` (output `results/timing_all/`, copied to `results_revision/r2/timing/session/`) |

The forcing-family GPU runs need the regenerated data: attach the output of the
`--gen` version. Its `results/gen/forcing_<kind>_classical.json` must reproduce
`results_revision/r1/aux/forcing_<kind>_classical.json` (closed-form error
0.05778 for bumps, 0.11237 for patches).

Every session builds a Python 3.9 environment pinned to the earlier runs'
versions (NumPy 2.0.2, SciPy 1.13.1, PyTorch 2.8.0) in `/kaggle/temp` with
`uv`, which takes a minute or two. Results land in
`/kaggle/working/results/<folder>/`; download them into
`results_revision/r2/<folder>/` and rerun `python r2_collect.py`.

Limits as of December 2026: 12 h per session, GPU quota 30 h a week, CPU
sessions 4 vCPUs (2 physical cores, an AMD EPYC 7B12 or an Intel Xeon at
2.2 GHz, assigned at random) and 31 GB. Costs from different sessions must
therefore not be mixed: `--sizes --reps 3` times every method and network size
in one session. Kaggle sessions are not exclusive machines, so timing is
repeated in interleaved passes and reported with its spread. Timing uses 2 threads, one per physical core
(`--threads`, default 2): at 4 threads the dense solves of the reduced model at
rank 256 and 512 take 54 and 88 ms instead of 8 and 26 ms.
