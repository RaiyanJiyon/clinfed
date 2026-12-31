# Guide for JBHI Reviewers

This repository contains the complete, reproducible implementation for our paper on Federated Learning for ICU Mortality Prediction.

## Repository Structure

```
clinfed/
├── README.md                    # Main documentation with key results
├── CLEANUP_SUMMARY.md           # Documentation of repository cleanup
├── requirements.txt             # Python dependencies
├── run.py                       # Main entry point
│
├── src/                         # Core implementation (10 modules)
│   ├── config/                  # Configuration management
│   ├── data/                    # Data loaders and preprocessing
│   ├── evaluation/              # Metrics and visualization
│   ├── fl/                      # Federated learning algorithms
│   ├── models/                  # Model definitions
│   ├── training/                # Training logic (centralized & federated)
│   └── utils/                   # Utilities (logging, feature engineering)
│
├── experiments/                 # All experiment scripts (25 files)
│   ├── exp_clean_rebuild.py    # Main reproducibility script
│   ├── exp1_baseline.py        # Baseline experiments
│   ├── exp2_noniid.py          # Non-IID partitioning
│   ├── exp3_clients.py         # Client scalability
│   ├── exp4_aggregation_comparison.py  # Aggregation methods
│   ├── exp5_dropout_simulation.py      # Client dropout
│   ├── exp6_hyperparameter_sensitivity.py
│   ├── exp7_clinical_aggregation.py
│   ├── exp8_calibration_and_pr.py
│   └── ...                     # Additional experiments
│
├── scripts/                     # Data preprocessing (6 files)
│   ├── extract_eicu_cohort.py
│   ├── preprocess_eicu_data.py
│   ├── partition_eicu_hospitals.py
│   └── ...
│
├── paper/                       # LaTeX paper source
│   ├── main.tex                 # Main manuscript
│   ├── main.pdf                 # Compiled PDF
│   ├── references.bib           # Bibliography
│   └── figures/                 # All figures (25 PDFs/PNGs)
│
├── results/                     # Experimental results
│   ├── clean_rebuild/           # Main reproducibility results
│   ├── plots/                   # Generated plots and CSVs
│   ├── summary/                 # Summary tables and logs
│   ├── trials/                  # Statistical validation trials
│   └── reproducibility/         # Reproducibility metadata
│
├── data/                        # Data cache (not included in repo)
│   └── cache/                   # Preprocessed cohorts
│       ├── mimic_iv_cohort.csv
│       ├── eicu_cohort_processed.csv
│       └── eicu_partitioned/    # Hospital partitions
│
└── notebooks/                   # Exploratory analysis
    └── exploration.ipynb
```

## Quick Reproducibility Check

The entire paper can be reproduced by running a single script:

```bash
# Install dependencies
pip install -r requirements.txt

# Run all experiments (requires PhysioNet data access)
python experiments/exp_clean_rebuild.py
```

This generates:
- All CSV results in `results/clean_rebuild/`
- All figures in `paper/figures/`
- Complete in ~7 minutes on CPU

## Key Files for Review

### Primary Implementation
- `src/training/federated.py` - Core federated learning trainer
- `src/fl/privacy.py` - Differential privacy (DP-SGD)
- `src/fl/robust_aggregation.py` - Byzantine-robust aggregators
- `src/data/loader.py` - Data loading and partitioning

### Main Experiments
- `experiments/exp_clean_rebuild.py` - Full reproducibility suite
- `experiments/exp_jbhi_final.py` - JBHI-specific experiments
- `experiments/regenerate_all_figures.py` - Figure generation

### Results
- `results/clean_rebuild/table1_benchmark_5seed.csv` - Main benchmark (Table I)
- `results/clean_rebuild/table2_byzantine_5seed.csv` - Byzantine robustness (Table II)
- `results/clean_rebuild/table4_external_val_5seed.csv` - External validation (Table IV)

## Data Requirements

The experiments require two PhysioNet datasets:
1. MIMIC-IV v2.2 (requires credentialed access)
2. eICU-CRD v2.0 (requires credentialed access)

Preprocessed cohorts are cached in `data/cache/` (not included in repository due to PhysioNet terms of use).

## Code Quality

- **No build artifacts**: All .aux, .log, .pyc files removed
- **No backup files**: All *_backup*, *_old* files removed  
- **No development docs**: Internal planning documents removed
- **Clean commits**: Well-documented git history
- **Modular design**: Clear separation of concerns
- **Reproducible**: Single script reproduces all results

## Questions?

For questions about the code or experiments, please refer to:
- README.md - Main documentation and results summary
- CLEANUP_SUMMARY.md - What was removed and why
- Paper comments in main.tex

---

**Last Updated**: December 31, 2024  
**Repository Status**: Clean and ready for review ✓
