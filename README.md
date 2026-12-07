# Temporal Context and Signal Loss Tests for Single-Channel Sleep Staging

Code for the paper **"Extending an In-Ear EEG Validation Study with Temporal Context and Signal Loss Tests for Single-Channel Sleep Staging"** by Sommaiyah Munem, Wafa E Zahra and Kanza Hamid (Department of Artificial Intelligence, FAST-NUCES, Islamabad).

The paper extends the in-ear EEG validation study of Borges et al. (2024, *J. Sleep Res.*, doi:10.1111/jsr.14368) using the public ISRUC-Sleep dataset. It asks two questions:

1. Does temporal context (neighbouring-epoch features or HMM smoothing) help a single EEG channel catch up with a six-channel montage?
2. How do single- and multi-channel models degrade when parts of the signal are lost?

A scalp derivation (C4-A1) stands in for the single in-ear channel (SINGLE), and six scalp derivations stand in for polysomnography (MULTI).

---

## Repository structure

```
phase2/
├── README.md
├── requirements.txt
├── src/
│   ├── p2_common.py            shared code: features, RF cross-validation, HMM/Viterbi,
│   │                           evaluation, signal corruption, robustness runner
│   ├── load_isruc.py           reads one ISRUC subject (.rec + expert labels)
│   ├── preprocess.py           band-pass, resampling, epoching, z-scoring
│   ├── build_dataset.py        processes all subjects, writes subjects.csv
│   ├── make_splits.py          subject-wise 5-fold split (seed 42)
│   ├── sleep_metrics.py        sleep metrics and expert agreement
│   ├── agreement_stats.py      sleep-metric agreement statistics
│   ├── validate_predictions.py checks the format of prediction files
│   └── check_env.py            environment check
├── notebooks/
│   ├── 01_data_preparation.ipynb        loading, pre-processing, splits, expert agreement
│   ├── 02_yasa_baseline.ipynb           pre-trained YASA baseline on SINGLE
│   ├── 03_temporal_context.ipynb        neighbouring-epoch features, context ablation,
│   │                                    Wilcoxon tests, one vs six channels
│   ├── 04_hmm_and_error_analysis.ipynb  HMM smoothing, HMM Wilcoxon tests,
│   │                                    per-stage sensitivity, confusions, hypnograms
│   └── 05_robustness.ipynb              electrode loss and channel dropout tests
└── results/
    ├── *.csv                   all result tables used in the paper
    ├── predictions/            per-epoch predictions of every model
    └── figures/                figures used in the paper
```

---

## Requirements

- Google Colab (the free CPU runtime is enough; no GPU is needed), or Python 3 locally
- Packages (also in `requirements.txt`):

```
numpy
pandas==2.2.3
scipy
scikit-learn
mne
matplotlib
seaborn
yasa
statsmodels
```

Install with:

```
pip install -r requirements.txt
```

Each notebook also installs what it needs in its first cell when run in Colab.

---

## Dataset

The data are **not** included in this repository. ISRUC-Sleep is public and can be downloaded from https://sleeptight.isr.uc.pt/ (Khalighi et al., 2016). Please follow its terms of use.

We use:

- **Subgroup III** (healthy): subjects 1 to 10, named C3_01 to C3_10
- **Subgroup I** (patients): subjects 1 to 15 except subject 8, named C1_01 to C1_15. C1_08 is excluded because it lacks the F3 and F4 derivations.

This gives 24 nights and 21,576 scored 30-second epochs. The first expert's scoring is the reference. The second expert's scoring is used only for the inter-scorer agreement in notebook 01; subjects C3_08 to C3_10 are left out of that agreement because their second-expert files are identical to the first.

### Expected folder layout

The notebooks are written for Google Drive. Download and extract the two subgroups so that each subject has its own numbered folder, then place this repository inside a folder called `sleep_project`:

```
MyDrive/
├── ISRUC-Sleep-I/          1/1.rec, 1/1_1.txt, 1/1_2.txt, ... 15/
├── ISRUC-Sleep-III/        1/ ... 10/
└── sleep_project/
    ├── data/processed/     created by notebook 01 (one .npz per subject + splits.csv)
    ├── results/            created by notebooks 01 and 02
    └── phase2/             this repository
```

### Adjusting paths to your own setup

The paths in the notebooks are set for the Google Drive layout shown above (for example `/content/drive/MyDrive/sleep_project`). If your folders are arranged differently, or you run the notebooks outside Colab, change the path variables in the first cells of each notebook before running it. These are `PROJECT_ROOT`, `DATA_DIR`, `OUT_DIR`, `P2_DIR`, `PRED_DIR`, `FIG_DIR` and `FEATURE_CACHE`, and the `os.chdir(...)` and `sys.path.insert(...)` lines. In notebook 01, also update the raw data folders (`ISRUC-Sleep-I` and `ISRUC-Sleep-III`) in `src/load_isruc.py`. Nothing else in the code depends on the folder layout.

### Included results

The `results/` folder in this submission contains the result tables, figures and prediction files produced by the notebooks, so every number in the paper can be checked without rerunning the code.

Notebook 04 compares its k = 0 random forest with the earlier k = 0 predictions `rf_SINGLE.csv` and `rf_MULTI.csv`, which are included in `results/predictions/`. Before running notebook 04, place these two files in `sleep_project/results/predictions/` (the `P1_DIR / "predictions"` path in the notebook), or adjust that path to wherever you keep them.

---

## How to reproduce the results

Run the notebooks in order, each from top to bottom. The output of each notebook is used by the next one.

| Step | Notebook | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_data_preparation` | Reads the raw recordings, keeps the six EEG derivations (F3-A2, C3-A2, O1-A2, F4-A1, C4-A1, O2-A1), band-passes 0.5 to 35 Hz, resamples 200 to 100 Hz, z-scores each channel, cuts 30 s epochs, makes the 5-fold split and computes expert agreement | `data/processed/*.npz`, `splits.csv`, inter-scorer kappa |
| 2 | `02_yasa_baseline` | Applies the pre-trained YASA stager to C4-A1 without retraining | `predictions/yasa_SINGLE.csv` |
| 3 | `03_temporal_context` | Random forest with k = 0, 1, 2, 3, 5 neighbouring epochs and night normalisation, for SINGLE and MULTI; Wilcoxon tests; exports k = 1 probabilities | `context_ablation.csv/.png`, `per_subject_kappa.csv`, `wilcoxon_tests.csv`, `one_vs_six_channels.csv`, `predictions/rf_*` |
| 4 | `04_hmm_and_error_analysis` | HMM/Viterbi smoothing on the k = 0 and k = 1 models (needs `rf_SINGLE_k1_proba.csv` and `rf_MULTI_k1_proba.csv` from step 3); error analysis | `hmm_results.csv`, `hmm_summary_table.csv`, `per_subject_kappa_hmm.csv`, `hmm_wilcoxon.csv`, `per_stage_sensitivity.csv`, `key_confusions.csv`, figures |
| 5 | `05_robustness` | Trains on clean data, corrupts only the test subjects' signals (electrode loss, channel dropout), re-extracts features and predicts without retraining | `robustness.csv`, `robustness_raw_*.csv.gz`, `robustness_kappa.png`, `robustness_drop.png` |

Notebook 03 trains 12 cross-validated models and is the slowest step. It saves each finished run, so if the Colab runtime disconnects you can rerun it and it continues from where it stopped.

---

## Where each table and figure comes from

| Paper | Source notebook | File(s) in `results/` |
|---|---|---|
| Fig. 1 (workflow) | drawn in LaTeX | – |
| Table I, Fig. 2 (context ablation) | 03 | `context_ablation.csv`, `context_ablation.png`, `wilcoxon_tests.csv`, `per_subject_kappa.csv` |
| Table II (main comparison) | 04, 02 | `hmm_results.csv`, `hmm_summary_table.csv`; YASA row from `staging_metrics_yasa_SINGLE.csv` |
| Table III (Wilcoxon tests) | 03, 04 | `one_vs_six_channels.csv`, `wilcoxon_tests.csv`, `hmm_wilcoxon.csv` |
| Table IV (results by group) | 04, 02 | `hmm_results.csv`, `staging_metrics_yasa_SINGLE.csv` |
| Table V, Fig. 3 (stages and confusions) | 04 | `per_stage_sensitivity.csv`, `key_confusions.csv`, `figures/per_stage_sensitivity.png` |
| Fig. 4 (hypnogram) | 04 | `figures/hypnogram_SINGLE_C1_11.png` |
| Table VI, Fig. 5 (signal loss) | 05 | `robustness.csv`, `figures/robustness_kappa.png` |
| Table VII (base paper comparison) | 04, 02 | patient rows of `hmm_results.csv` and `staging_metrics_yasa_SINGLE.csv`; base-paper values from Borges et al. (2024) |
| Expert agreement (kappa 0.78) | 01 | inter-scorer kappa table |

---

## Main settings and seeds

- **Cross-validation:** one subject-wise 5-fold split, stratified by group, seed 42 (`splits.csv`). All experiments use this split.
- **Features:** 8 per channel per epoch: relative delta, theta, alpha and beta power (Welch, 2 s windows, 50% overlap, divided by 0.5 to 30 Hz power), Hjorth activity, mobility and complexity, and kurtosis.
- **Random forest:** 500 trees, `class_weight="balanced"`, `random_state=42`, median imputation fitted on the training folds.
- **Context features:** night z-score of each feature plus k neighbouring epochs on each side (edges reuse the nearest epoch); k in {0, 1, 2, 3, 5}. Best k = 1.
- **HMM:** transition matrix, initial distribution and stage priors estimated from training-fold labels only, with add-one smoothing; emission score log p(s|x) − λ log P(s); Viterbi decoding. Main setting λ = 1, ablation λ = 0.
- **Signal loss:** electrode loss sets random 2 to 15 minute segments to zero until 5, 10, 20 or 30% of the night is affected (each MULTI channel independently); channel dropout zeroes 1, 2 or 3 of the six channels for the whole night. Each corruption uses the seed (42 + CRC32("subject|type|level")) mod 2^32, so every model sees the same corrupted signal.
- **Statistics:** Cohen's kappa per subject; two-sided Wilcoxon signed-rank test on the 24 paired kappas; α = 0.01.

No trained models are saved. All models are retrained by the notebooks in a few steps on a CPU runtime.

---

## External code and libraries

- **YASA** (Vallat and Walker, 2021, *eLife* 10:e70092) is used as a pre-trained sleep stager in notebook 02, without changes.
- **MNE-Python** is used to read the EDF recordings; **scikit-learn**, **SciPy**, **NumPy** and **pandas** are used throughout.
- All other code (data preparation, features, context features, HMM smoothing, evaluation and signal loss tests) was written by the authors.

---

## Citation

If you use this code, please cite the paper above and the original study:

> D. F. Borges et al., "A custom-built single-channel in-ear electroencephalography sensor for sleep phase detection: an interdependent solution for at-home sleep studies," *J. Sleep Res.*, 2024, e14368.

> S. Khalighi, T. Sousa, J. M. Santos, and U. Nunes, "ISRUC-Sleep: A comprehensive public dataset for sleep researchers," *Comput. Methods Programs Biomed.*, vol. 124, pp. 180–192, 2016.
