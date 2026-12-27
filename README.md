# spectral-pideeponet-elasticity

## Requirements

Python 3.10+, `torch`, `numpy`, `scipy`, `pandas`, `matplotlib`.

```bash
pip install torch numpy scipy pandas matplotlib
```

## Entry points

| Script | Purpose |
|---|---|
| `continuum_elasticity_pideeponet_publication_study.py` | Original main study (PI vs data-only spectral DeepONet, ablations, seeds) |
| `cmame_extended_study.py` | Extended study (FNO baseline, FEM timing, noise, OOD) |
| `revision_new_benchmarks.py` | Revision experiments: non-sine forcings with FEM ground truth, ν sweep, capacity-matched FNO, accuracy–cost Pareto data, OOD capacity ablation. Start with `--selftest` (FEM convergence check). |
| `revision_final_additions.py` | LSFEM stress baseline (`--lsfem_selftest`, `--lsfem_stress_table`) and heterogeneous-inclusion benchmark (`--hetero_selftest`, `--hetero_gen_part`, `--hetero_merge`, `--hetero_fem_timing`) |
| `revision_chunk_runner.py` | Checkpoint/resume training driver for all revision models, including the least-squares-anchored branch and the rational-feature anchored variants. Run repeatedly until `ALL_JOBS_DONE`: `python revision_chunk_runner.py 3600` |
| `linear_baseline.py` | Closed-form linear read-out baseline (Table: linear-optimal calibration) |
| `hetero_linear.py` | Closed-form feature-basis baselines for the heterogeneous case (linear / bilinear / quadratic / rational-in-k) |
| `fair_fem_timing.py` | Amortized (factorization-reuse) FEM timing across mesh refinement |
| `aliasing_quantification.py` | Spectral aliasing of the equilibrium operator + conditioning of the coefficient-to-feature map |

## Strong-baseline benchmark (reframed study)

These scripts add the strong classical baselines and the heterogeneous
modulus-field benchmark used in the accuracy–speed–memory comparison.

| Script | Purpose |
|---|---|
| `rom_baseline.py` | POD–Galerkin reduced-order model on the fixed-operator (K=16) benchmark; sweeps POD rank, reports error, online cost, and on-disk basis size |
| `hetero_field.py` | Route-B physics: random log-normal `E(x)`-field Q4 FEM. `K(E)=Σ_e E_e K_e^{(1)}` re-factorized per query. `--selftest` verifies `E≡1` reproduces the homogeneous solver and checks mesh convergence |
| `hetero_field_gen.py` | Ground-truth generator for the `E(x)`-field benchmark (chunk-friendly for Slurm arrays; `--merge` to assemble) |
| `route_b.py` | Trains the `E(x)`-conditioned models: `spectral_e` (exact-BC sine trunk, branch ingests f + cosine projection of log E) and `fno_e` (5-channel FNO); variable-coefficient Navier–Cauchy residual |
| `eval_route_b.py` | Capstone eval of a trained checkpoint: field accuracy, UQ-propagation QoI distributions (strain energy, peak von Mises), and the resource ledger row |
| `rom_field.py` | POD–Galerkin ROM over the `E(x)` family (per-query assemble + project + solve); POD floor, ROM error, and the rank-vs-cost cliff |
| `ledger.py` | Master accuracy–time–RAM–disk ledger across a resolution sweep for FEM and ROM on both benchmarks (`--driver`); per-method RAM measured in isolated subprocesses |
| `make_figures.py` | Generates the benchmark figures (accuracy–cost Pareto, POD spectra, ROM cost cliff) from the ledger/ROM JSONs |
| `cluster/*.sh` | Slurm job scripts (RIT SPORC) for data generation, training, ROM/ledger runs, and evaluation |

## Typical reproduction order

```bash
python revision_new_benchmarks.py --selftest        # verify FEM (O(h^2) rates)
python revision_final_additions.py --lsfem_selftest # verify LSFEM
python revision_final_additions.py --hetero_selftest
python aliasing_quantification.py
python fair_fem_timing.py
python revision_new_benchmarks.py --exp pareto
python revision_final_additions.py --hetero_gen_part tr 1000 0 1000
python revision_final_additions.py --hetero_gen_part te 200 0 200
python revision_final_additions.py --hetero_merge
python revision_chunk_runner.py 100000              # all training jobs
python linear_baseline.py
python hetero_linear.py
python revision_final_additions.py --lsfem_stress_table
```

## Nonlinear benchmark (finite-strain hyperelasticity)

The complement to the linear study. At errors of 2-3 % the learned operators
are far cheaper per query than any reduced-order model; below that error only
the reduced-order model is available.

| Script | Purpose |
|---|---|
| `nonlinear_fem.py` | Compressible Neo-Hookean plane-strain FEM (total-Lagrangian Q4, Newton--Raphson, analytical consistent tangent). `--selftest` verifies the tangent, the linear small-strain limit, and finite-strain convergence |
| `nonlinear_gen.py` | Ground-truth generator: smooth body force → displacement via Newton FEM, scaled into the finite-strain regime |
| `nonlinear_train.py` | Trains the `E`/nonlinear-conditioned spectral DeepONet and FNO on the hyperelastic map |
| `pod_deim.py` | The classical reduced-order baselines: POD--Galerkin reduced Newton and the hyper-reduced POD--DEIM (trajectory force snapshots, greedy point selection, sample-mesh assembly). `--selftest` verifies both |
| `nonlinear_ledger.py` | Final accuracy--cost ledger (Newton-FEM, POD--Galerkin, POD--DEIM, neural), all timed on one CPU with the analytical tangent |
| `nonlinear_rom.py` | Standalone reduced-order-model utilities for the nonlinear case |
| `make_figures.py` | Figures 14 (smooth/rough crossover) and 15 (nonlinear Pareto) |

## First revision (R1) scripts

The first revision's numbers came from the scripts below. The learned models and
timings have since been redone (next section); the data generators and the
finite-element errors are still in use. Each learned model is
selected on a validation split and the test set is evaluated once; the
residual weight is chosen on validation for every model. Older scripts that
selected on the test set or timed batched throughput as latency
(`continuum_elasticity_pideeponet_publication_study.py`,
`cmame_extended_study.py`, `revision_chunk_runner.py`, `nonlinear_train.py`,
`time_nonlinear_cpu.py`) are kept for provenance, each with a note at the top
saying what replaces it.

| Script | Purpose |
|---|---|
| `canonical_linear.py` | Canonical configuration of the manufactured benchmark (plain, anchored, data-only spectral branches and FNO, seeds 42-44) |
| `ablation_canonical.py` | Residual-weight, trunk-capacity and training-size ablations under the canonical protocol |
| `aux_linear_v2.py` | Poisson-ratio sweep, out-of-distribution ablation, capacity-matched FNO, non-sine forcing families |
| `gen_forcing_v2.py` | Non-sine forcing data (Gaussian bumps, patch loads) with the refined-mesh FEM reference |
| `eval_canonical_extras.py` | Noise, out-of-distribution and field-snapshot evaluations from the canonical checkpoints |
| `select_per_model.py`, `select_forcing.py`, `select_weights.py` | Residual weight per model and per benchmark, chosen on validation error |
| `route_b.py` | Heterogeneous and rough modulus-field training (validation-selected) |
| `hetero_anchored.py` | Anchored vs plain branch on the heterogeneous benchmark |
| `hetero_fem_refine.py` | FEM mesh refinement on the smooth and rough modulus fields |
| `nonlinear_gen.py`, `nonlinear_fem_fast.py` | Finite-strain data generation and the vectorized Newton solver |
| `nonlinear_train_v2.py` | Finite-strain operator training with a train/validation/test split |
| `nonlinear_classical_full.py`, `pod_deim_v2.py` | POD-Galerkin and POD-DEIM on all 397 test cases, DEIM size chosen on validation |
| `timing_linear_v3.py`, `timing_classical_all.py`, `timing_hetero_all.py`, `timing_nonlinear_v3.py` | Every timing in the first revision: trained checkpoints, single-query and batched, exclusive four-thread allocation |
| `collect_r1.py`, `build_linear_sel_summaries.py` | Collect result files and print the quantities quoted in the paper |
| `make_r1_figures.py`, `make_metric_figures.py`, `make_figures.py`, `fig15_nonlinear.py`, `make_timing_tables.py` | Figures and table bodies, generated from the result files in `results_revision/` |

## Second revision (R2) scripts

Every learned result in the current paper comes from these scripts and from the
result files in `results_revision/r2/`. Inputs, outputs and losses are
normalized, training runs until the validation error stops decreasing, the
initial state is a selection candidate, and all hyperparameters are chosen on
validation.

| Script | Purpose |
|---|---|
| `r2_common.py` | Models, normalization, losses, plateau schedule and evaluation shared by all R2 runs |
| `r2_linear.py` | Manufactured benchmark, and the training-size, Poisson-ratio, out-of-distribution and non-sine forcing runs: spectral branch (plain, anchored) and FNO |
| `r2_hetero.py` | Smooth and rough modulus fields: spectral branch with cosine or convolutional material encoding, plain and anchored, and FNO |
| `r2_nonlinear.py` | Learned operators at finite strain, with per-case test errors |
| `r2_nonlinear_classical.py` | Load increments, POD rank sweep and POD-DEIM at finite strain |
| `r2_darcy.py` | Check of the FNO on the Darcy-flow benchmark of Li et al. (2021) |
| `r2_repr_floor.py` | Projection error of the sine trunk on the modulus-field benchmarks |
| `r2_collect.py` | Selects on validation and writes `results_revision/r2/summary.json`, including the paired finite-strain comparison |
| `r2_select_ckpts.py`, `r2_eval_linear.py` | Checkpoint lists; noise, out-of-distribution and field evaluations |
| `r2_timing_linear.py`, `r2_timing_hetero.py`, `r2_timing_nonlinear.py` | Per-query cost of every method, from input field to output field |
| `r2_timing_sizes.py` | Untrained networks of every size tried, for the timing session |
| `r2_timing_tables.py` | Merges the three passes of the timing session (`results_revision/r2/timing/session/`), compares them with an earlier session on another processor, and prints the table rows |
| `r2_figures.py` | All figures of the current paper |

`cluster/r2*.txt` and `cluster/ospool/jobs.txt` list the training runs;
`cluster/kaggle/` holds the notebook runner used for the last of them and for
all timings.

```bash
python r2_collect.py          # summary.json from the run files
python r2_timing_tables.py    # merged timings and table rows
python r2_figures.py          # figures
```

Run the figure and table scripts from the repository root. They read only the
files in `results_revision/` and write the figures to
`../CompMech_submission_ready/` (the manuscript folder next to the
repository), which they create if it does not exist.

## License

MIT; see `LICENSE`.
