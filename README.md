# Federated Learning for ICU Mortality Prediction on Heterogeneous Clinical Data

[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/downloads/)
[![scikit-learn 1.8](https://img.shields.io/badge/scikit--learn-1.8-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![IEEE JBHI](https://img.shields.io/badge/IEEE-JBHI-blue.svg)](paper/main.pdf)

A reproducible, true multi-round federated learning benchmark for ICU in-hospital mortality prediction under Non-IID care-unit partitioning, differential privacy (DP-SGD), Byzantine poisoning attacks, and zero-shot cross-hospital external validation.

## Key Results (Clean Rebuild — True 10-Round Unified SGD)

Every primary table and figure in [`paper/main.pdf`](paper/main.pdf) is reproduced by a single script: [`experiments/exp_clean_rebuild.py`](experiments/exp_clean_rebuild.py), saving all outputs under [`results/clean_rebuild/`](results/clean_rebuild/).

### Unified 5-Seed MIMIC-IV Benchmark (7 Care Units, 65,273 Unique Patients, 27 Active Features)

All models use balanced class weighting, 70/15/15 stratified splits (seeds `42, 123, 456, 789, 1000`), and **identical Platt calibration** on validation data before thresholding:

| Configuration | AUROC (mean ± SD) | AUPRC | Recall (τ=0.39) | Prec (τ=0.39) | Prec (@85% Rec) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Centralized LR (Platt) | 0.8899 ± 0.0074 | 0.6283 ± 0.0170 | 46.1% ± 1.3% | 69.9% ± 1.7% | 29.8% |
| FedAvg (Platt) | 0.8826 ± 0.0077 | 0.6183 ± 0.0176 | 45.1% ± 1.5% | 70.3% ± 2.4% | 27.3% |
| FedProx (μ=0.1, Platt) | 0.8823 ± 0.0078 | 0.6162 ± 0.0176 | 45.0% ± 1.5% | 70.0% ± 2.3% | 27.5% |
| FedF2 (γ=0.5, Platt) | 0.8818 ± 0.0083 | 0.6177 ± 0.0175 | 45.4% ± 1.4% | 70.4% ± 2.0% | 27.4% |
| Median (Platt) | 0.8790 ± 0.0068 | 0.6102 ± 0.0151 | 44.4% ± 1.4% | 69.8% ± 1.9% | 26.7% |
| Krum (m=3, Platt) | 0.8637 ± 0.0099 | 0.5790 ± 0.0185 | 41.8% ± 2.2% | 69.0% ± 1.4% | 23.9% |
| FedAvg + Clip-Only (C=1.0) | 0.8686 ± 0.0093 | 0.6025 ± 0.0164 | 43.4% ± 1.5% | 74.7% ± 1.9% | 24.6% |
| FedAvg + DP-SGD (σ=4.80) | 0.8692 ± 0.0065 | 0.5972 ± 0.0164 | 42.8% ± 0.8% | 73.8% ± 1.8% | 24.5% |

- **Local-only ICU reference (5 seeds):** mean `0.8676 ± 0.0061`, best single ICU `0.8796 ± 0.0072`.
- **Clipping-only ablation:** per-sample clipping (`C=1.0, σ=0`) accounts for nearly the entire clean DP AUROC drop (`0.8826 → 0.8686` vs. `0.8692` with `σ=4.80` noise).
- **Worst-case client RDP privacy budgets** (smallest unit Neuro SICU, `n=931`, `B=64`, `T=10`, `E=1`, `δ=1e-5`): `σ=4.80 → ε=0.90` (mean client `0.34`), `σ=1.26 → ε=4.87` (`1.69`), `σ=0.78 → ε=12.75` (`4.99`), `σ=0.55 → ε=28.19` (`14.20`).

### 5-Seed Byzantine Robustness (True 10-Round SGD, Krum m=3)

Under 3-of-7 label-flip attacks: **Krum** `0.8688 ± 0.0101`, **Median** `0.8656 ± 0.0047`, **FedAvg** `0.7245 ± 0.1266`, **FedProx** `0.7210 ± 0.1250`, **FedF2** `0.6729 ± 0.0852`.  
With DP-SGD (`σ=4.80`, 3 seeds) under 3-of-7 label-flip: **Krum** `0.8036 ± 0.0229`, **Median** `0.7033 ± 0.0307`, **FedAvg** `0.6047 ± 0.0668`.

### Frozen Zero-Shot External Validation (MIMIC-IV → 131,517 eICU-CRD, 207 Hospitals, 25 Non-Constant Shared Features)

Excludes `gender_M` (absent in eICU-CRD) and `insurance_medicare` (constant `1.0` in eICU-CRD):

| Model (trained on MIMIC-IV) | eICU AUROC (mean ± SD) | eICU AUPRC (mean ± SD) |
| :--- | :---: | :---: |
| Centralized LR (C=1.0, default) | 0.7954 ± 0.0128 | 0.3911 ± 0.0279 |
| Centralized LR (C=0.01, tuned) | 0.8070 ± 0.0050 | 0.4150 ± 0.0139 |
| FedAvg | 0.8028 ± 0.0053 | 0.3870 ± 0.0164 |
| Krum (m=3) | 0.8108 ± 0.0050 | 0.4174 ± 0.0141 |
| **Median** | **0.8142 ± 0.0025** | **0.4200 ± 0.0097** |

Paired t-test (Median vs. tuned Centralized LR): `t = 3.02, p = 0.0391`.

## Reproduce Everything

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Place PhysioNet credentialed caches at:
#   data/cache/mimic_iv_cohort.csv
#   data/cache/eicu_cohort_processed.csv
python experiments/exp_clean_rebuild.py
```

The script completes in under 7 minutes on CPU, verifies `max|w_10 - w_1| > 0` for every aggregator, writes all CSVs to `results/clean_rebuild/`, and regenerates the PDF figures in `paper/figures/`.

## Key Files

- `src/training/federated.py` — Unified true multi-round class-weighted SGD trainer (non-private & DP-SGD share the exact same optimizer).
- `experiments/exp_clean_rebuild.py` — End-to-end reproducible experiment and plotting suite.
- `results/clean_rebuild/` — All CSV outputs matching Tables I, II, IV, V, VI, and VII.
- `paper/main.tex` & `paper/main.pdf` — IEEE JBHI manuscript (12 pages).

## Known Limitations

- In the cached MIMIC-IV cohort, five extraction columns (`platelet_min`, `inr_max`, `sofa_score`, `sapsii_score`, `charlson_index`) are all-zero placeholders, leaving 27 active predictors.
- `StandardScaler` is fit globally on pooled training partitions rather than via federated moment aggregation.
- Local DP-SGD uses shuffled mini-batch epochs, approximated by Poisson-subsampled RDP accounting.

## Citation

```bibtex
@article{jiyon2026federated,
  title={Federated Learning for ICU Mortality Prediction on Heterogeneous Clinical Data},
  author={Jiyon, Md. Raiyan Ur Rahman and Islam, Md. Naimul and Uddin, Mohammad Shorif},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2026}
}
```
