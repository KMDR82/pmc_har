# Sensor-Failure Processes and Missing-Modality Evaluation in Wearable HAR

Code, extracted failure traces, simulator, and result tables for the paper:

> Sample-level random masking overestimates sensor-failure robustness in
> wearable activity recognition.
> *Pervasive and Mobile Computing*, under revision (2026).

The original submission was titled "Random masking overestimates
missing-modality robustness in wearable human activity recognition:
evaluation under empirically calibrated sensor-failure processes". The
material added during the first revision is described in
[Revision 1](#revision-1-december-2026).

The study characterizes how data loss actually occurs in the raw
recordings of public HAR benchmarks (PAMAP2, OPPORTUNITY), builds a
trace-calibrated failure-process simulator from those measurements, and
re-evaluates missing-modality robustness and common defenses under
matched loss budgets across three datasets with leave-one-subject-out
cross-validation.

## Repository layout

```
notebook/          end-to-end pipeline (Kaggle notebook, self-healing cells)
                   and rev1_phase2.ipynb (revision experiments)
model/failure_sim.py   the failure-process simulator (regimes: burst,
                       persistent, gradual, iid)
output/            all result CSVs and split/device metadata
output/rev1/       results added in the first revision
fig/               figure sources: per-figure data CSVs, generation
                   scripts output (PNG+PDF, 300 dpi), draw.io sources
```

## Environment

Experiments ran on Kaggle (2x T4 GPU) with the default image: Python
3.12.13, PyTorch 2.10.0 (CUDA 12.8), NumPy 2.0.2, pandas 2.3.3, SciPy
1.16.3, scikit-learn 1.6.1, matplotlib 3.10.0; exact pins are in
`requirements.txt`. No package outside the stock image is required. Total compute for a cold
reproduction is roughly 8 to 10 GPU hours; all training and evaluation
cells checkpoint their work and skip completed items, so partial reruns
are cheap.

## Data

The three datasets are public and are downloaded automatically by the
notebook from the UCI repository:

- PAMAP2 (raw, uncleaned protocol files; wireless IMUs at 100 Hz)
- OPPORTUNITY (raw session files; wired IMUs at 30 Hz plus wireless
  accelerometers used for failure characterization)
- MHEALTH (Shimmer devices at 50 Hz)

Raw files are parsed once into per-subject window tensors under
`dataset/proc/`; the raw NaN patterns are consumed before any
interpolation to extract the failure traces.

## Reproducing the results

1. Open the notebook on Kaggle (or any machine with a GPU) and run all
   cells in order. The bootstrap cell creates the folder tree and
   downloads the datasets; the restore cell reuses artifacts from an
   attached previous version when present.
2. Constants live in a single configuration cell: window length 2 s,
   50% overlap, label purity 0.5, training seeds (42, 43, 44), mask
   seeds (0, 1, 2), modality-dropout rate 0.2, epochs 30, batch 128,
   Adam 1e-3, and the calibration map
   `{pamap2: pamap2, opportunity: opportunity, mhealth: opportunity}`.
   Every number reported in the paper derives from these constants and
   the seeds; nothing is tuned per condition.
3. Tables in the paper map to CSVs as listed below; the figure data CSVs
   under `fig/` regenerate every figure without rerunning experiments.

## Using the simulator alone

```python
import failure_sim as fsim
fsim.set_pools(fsim.load_pools("output"))     # empirical duration pools

sim = fsim.FailureSim("burst", calibration="opportunity",
                      seed=0, rate_scale=10)
mask = sim.mask(n_samples=54000, n_devices=3)  # True = available
```

Regimes: `burst` (on-off renewal resampled from empirical durations;
`rate_scale` divides gap durations), `persistent` (one uniformly chosen
device dies at a uniform onset), `gradual` (60 s linear ramp to complete
loss), `iid` (Bernoulli comparison condition, `iid_p`). Parametric fits
(discretized Pareto, lognormal, spliced lognormal-body Pareto-tail) are
included as a portable fallback for users without traces.

## Output files

Evaluation results (one row per dataset x fold x condition x mask seed):

| file | content |
|---|---|
| `eval_results.csv` | clean-trained baseline under structured regimes and budget-matched iid twins (`iid@<regime>` rows), seed 42 |
| `eval_results_seedmain.csv` | same protocol for training seeds 42-44 with three comparators: `structured`, `iid_sample`, `iid_window` |
| `eval_results_defenses.csv` | mdrop and faware2 under structured regimes |
| `eval_results_variants.csv` | single-component variants fawareP and fawareB |
| `eval_results_imputer.csv` | reconstruction front-end (ConvImputer + frozen baseline) |

Aggregated tables (paper tables derive from these):

| file | paper table |
|---|---|
| `main_table_median.csv`, `main_table_3seed.csv` | structured vs iid gaps (Table: main comparison) |
| `matrix_table.csv`, `defense_table_median.csv` | defense families |
| `wilcoxon_tests.csv`, `wilcoxon_holm.csv` | paired tests with Holm correction |
| `ablation_devices.csv`, `ablation_window.csv` | device-subset and window-length ablations |
| `calib_loso.csv` | leave-one-unit-out calibration fidelity |
| `baseline_results.csv`, `*_clean_results.csv` | clean-test scores |

Failure characterization:

| file | content |
|---|---|
| `pamap2_run_lengths.csv`, `opportunity_run_lengths.csv` | every interior missing run (device, session, duration, boundary flag) |
| `pamap2_gaps.csv`, `opportunity_gaps.csv` | availability gaps between runs |
| `splits.json`, `device_maps.json` | LOSO folds and device-to-channel maps |

## Figures

Each figure ships with its plotted data (`fig/fig*_*.csv`) and both PNG
and PDF at 300 dpi. `fig6_architecture.drawio` is the editable source of
the system diagram (Figure 1 of the revised manuscript; the file name is
kept from the original submission). `figA_arch_gaps.*` and
`figA_training_curves.*` are Figures B.7 and C.8 of the revised
manuscript.

## Revision 1 (December 2026)

The first revision adds the analyses requested by the reviewers. The
original experiments and their result files are unchanged.

**Additional classifier architectures** (Appendix B). A Transformer
encoder and the TPN encoder of Saeed et al. (2019) are trained as
baseline and modality-dropout models with the protocol of the main
experiments (Adam 1e-3, batch 128, 30 epochs, seeds 42-44) and evaluated
on the same 22 LOSO folds with the same failure masks. TPN is trained
supervised from random initialization, without its self-supervised
pretraining, with its fully connected head (1024 units) and L2 weight
decay 1e-4. The notebook also records 60-epoch training curves on fold 0
of each dataset with one training subject held out for validation
(Appendix C).

**Subject-level analyses** (Sections 4.3 and 4.4, Appendix A):
per-subject OPPORTUNITY gaps, leave-one-subject-out influence, and
subject-level bootstrap confidence intervals, computed from the released
result files of the original experiments.

Environment: local workstation (NVIDIA RTX 4500 Ada, WSL2 Ubuntu, conda
environment); package versions are listed in `requirements_rev1.txt`.
The revision notebook downloads the datasets from UCI, rebuilds the
windows with the original preprocessing, checks the window counts
against the original pipeline, and fetches the simulator, failure pools
and splits from this repository. It runs unattended, for example:

```
jupyter nbconvert --to notebook --execute notebook/rev1_phase2.ipynb \
    --output rev1_phase2_executed.ipynb --ExecutePreprocessor.timeout=-1
```

The full run (264 trainings, evaluation and training curves) took about
3.5 hours on the GPU above, of which about 3.1 hours were training. The project folder defaults to
`~/pmc_har_rev1` and can be changed with `PMC_REV1_BASE`.

| file (`output/rev1/`) | content | manuscript |
|---|---|---|
| `rev1_clean_results.csv` | clean macro-F1 per architecture, family, seed, fold | |
| `rev1_eval_archs.csv` | Transformer and TPN under structured, iid_sample and iid_window masks | |
| `rev1_arch_gaps.csv` | aggregated gaps, three architectures | Table B.13, Figure B.7 |
| `rev1_arch_gap_ci.csv` | subject-level bootstrap CIs of the gaps | Table B.14 |
| `rev1_arch_defense.csv` | modality dropout minus baseline, with CIs | Table B.15 |
| `rev1_arch_wilcoxon.csv` | pooled Wilcoxon tests with Holm correction | Table B.16 |
| `rev1_training_curves.csv`, `rev1_curve_summary.csv` | 60-epoch curves and their summary | Figure C.8 |
| `opp_per_subject_sample_gap.csv`, `opp_per_subject_window_gap.csv` | OPPORTUNITY gaps per subject | Table A.11 |
| `subject_bootstrap_ci.csv`, `loso_influence.csv`, `subject_level_gaps.csv` | subject-level CIs and leave-one-subject-out influence | Table A.12 |
| `subject_level_defense.csv`, `loso_defense_ranking.csv` | per-subject defense comparison | Section 4.4 |
| `table5_recomputed.csv` | main gap table recomputed from the released files | Table 5 |

The tail-threshold scan of Table A.10 is `output/opportunity_splice_scan.csv`.

**Note on seeding.** In `pmc_har_pipeline.ipynb`, the random generators
for the training-time augmentation masks (modality dropout and the
failure-aware families) are seeded with Python's built-in `hash()` of a
string. String hashing is randomized per process unless `PYTHONHASHSEED`
is set, so these training masks differ between reruns, and a rerun
reproduces the reported numbers up to seed-level variation rather than
exactly. The evaluation masks use fixed integer seeds and are not
affected. The revision notebook derives these seeds with `zlib.crc32`,
which is deterministic.

## Citation

If you use the traces, the simulator, or the evaluation protocol, please
cite the paper above. A BibTeX entry will be added upon publication.
