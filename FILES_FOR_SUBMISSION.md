# Files for IEEE JBHI Submission

## Paper Files ✅

### Main Document
- `paper/main.tex` - Main LaTeX document with updated numbers
- `paper/main.pdf` - Compiled PDF (436 KB, 9 pages)
- `paper/main.bib` - Bibliography (uses references.bib)
- `paper/references.bib` - All references
- `paper/IEEEtran.cls` - IEEE Transaction LaTeX class

### Figures (16 PDF files only, no PNG)
All figures in `paper/figures/` directory:
1. `fig_cal_pr.pdf` - Calibration and precision-recall curves
2. `fig_convergence.pdf` - 5-round convergence plot
3. `fig_external_val.pdf` - External validation results
4. `figure_dp_pareto.pdf` - **Main DP Pareto sweep figure** (newly generated)
5. `figure1_main_results.pdf` - Main performance comparison
6. `figure2_scalability.pdf` - Scalability analysis
7. `figure3_aggregation.pdf` - Aggregation strategies
8. `figure4_feature_drift.pdf` - Feature drift analysis
9. `figure5_privacy_tradeoff.pdf` - Privacy-utility tradeoff
10. `figure6_byzantine.pdf` - Byzantine robustness
11. `figure7_calibration.pdf` - Calibration results
12. `figure8_statistical_validation.pdf` - Statistical validation
13. `precision_recall_curves.pdf` - PR curves
14. `reliability_curves.pdf` - Reliability diagrams
15. `robustness_comprehensive_comparison.pdf` - Comprehensive robustness
16. `xgboost_comparison.pdf` - XGBoost comparison

**Note**: All PNG files removed - only PDFs kept for paper submission.

---

## Experimental Results ✅

### CSV Data (3 essential files)
Located in `results/plots/`:

1. **exp_table1_unified_5seed.csv** (3.2 KB)
   - Table 1: Primary performance metrics
   - 5 seeds × 7 configurations
   - Columns: seed, config, auroc, auprc, recall_39, prec_39

2. **exp_external_val_frozen_mimic_to_eicu.csv** (1.8 KB)
   - External validation results (MIMIC-IV → eICU)
   - 5 seeds × 4 models
   - Columns: seed, model, eicu_auroc, eicu_auprc, mimic_auroc, eicu_ece_mimic_platt

3. **exp_dp_pareto_sweep.csv** (8.6 KB)
   - Differential privacy Pareto sweep
   - 3 seeds × 5 epsilon values × 2 scenarios × 3 strategies
   - Columns: seed, epsilon, sigma, scenario, strategy, auroc, brier, ece

**All other old CSV files removed** (exp4-exp9, summaries, trials, etc.)

---

## Source Code ✅

### Core Implementation
- `src/training/federated.py` - **Restored sklearn LogisticRegression implementation**
- `src/training/federated.py.backup` - Backup of custom SGD version (for reference)
- `src/data/loader.py` - MIMIC-IV BigQuery loader
- `src/data/split.py` - Data splitting by care unit
- `src/evaluation/metrics.py` - Evaluation metrics
- `src/fl/privacy.py` - Differential privacy mechanism
- `src/fl/robust_aggregation.py` - Robust aggregation (Median, Krum)
- `src/config/config.py` - Configuration parameters

### Experiment Scripts
- `experiments/exp_jbhi_final.py` - **Main experiment script** (generates all 3 CSV files)
  - Runs Table 1 benchmark (5 seeds)
  - Runs external validation (5 seeds)
  - Runs DP Pareto sweep (3 seeds)
  - Generates figure_dp_pareto.pdf

### Data Scripts
- `scripts/preprocess_eicu_data.py` - eICU preprocessing
- `scripts/validate_data_integrity.py` - Data validation

---

## Data Files ✅

### Cached Cohorts (3 files, 48 MB total)
Located in `data/cache/`:

1. **mimic_iv_cohort.csv** (11 MB)
   - 55,069 patients from MIMIC-IV v3.1
   - 37 columns (27 active features + metadata)
   - Accessed: January 1, 2025

2. **eicu_cohort.csv** (19 MB)
   - 103,463 admissions from eICU-CRD
   - Raw cohort before processing

3. **eicu_cohort_processed.csv** (18 MB)
   - 103,463 admissions (processed)
   - Harmonized features for external validation

**Note**: Partitioned eICU files removed (can be regenerated if needed).

---

## Documentation ✅

### Submission Documents
- `README.md` - Project overview and setup instructions
- `READY_FOR_SUBMISSION.md` - Quick reference for submission
- `PAPER_UPDATE_SUMMARY.md` - Detailed update changelog
- `FILES_FOR_SUBMISSION.md` - This file

### Helper Scripts
- `update_paper_numbers.py` - Automated paper update script
- `cleanup_files.sh` - PNG and CSV cleanup script
- `final_cleanup.sh` - Final cleanup script
- `final_check.sh` - Submission readiness verification

---

## Files Removed (Not Needed) ❌

### Removed PNG Files
- All `paper/figures/*.png` (keep only PDFs)
- All `results/plots/figures/*.png`

### Removed Old Experiment Results
- `results/clean_rebuild/` - 17 CSV files from old experiments
- `results/summary/` - Old summary CSVs
- `results/trials/` - Experimental trials
- `results/plots/exp4-exp9*.csv` - Old experiment series
- `results/MULTI_DATASET_COMPARISON.csv`

### Removed Cached Partitions
- `data/cache/eicu_partitioned/` - Hospital partitions (can regenerate)

### Why These Were Removed
1. **PNG files**: LaTeX uses PDFs for better quality
2. **Old CSV files**: From previous experiment iterations, not used in paper
3. **Partitioned data**: Can be regenerated from main eICU cohort if needed

**Total space saved**: ~100 MB

---

## How to Regenerate Everything

### 1. Regenerate Data (if needed)
```bash
# Requires BigQuery access
python scripts/preprocess_mimic_iv.py
python scripts/preprocess_eicu_data.py
```

### 2. Run All Experiments
```bash
# Takes ~1 minute, generates all 3 CSV files + figure_dp_pareto.pdf
source .venv/bin/activate
python experiments/exp_jbhi_final.py
```

### 3. Compile Paper
```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Submission Package Contents

### For IEEE JBHI Submission:
1. **Paper PDF**: `paper/main.pdf` (436 KB, 9 pages)
2. **LaTeX Source**: `paper/main.tex` + `paper/references.bib`
3. **Figures**: All 16 PDFs in `paper/figures/`
4. **Supporting Material** (optional):
   - Source code repository link
   - 3 CSV result files
   - README with reproduction instructions

### Repository Structure
```
clinfed/
├── paper/
│   ├── main.tex               # Main paper
│   ├── main.pdf               # Compiled PDF ✓
│   ├── references.bib         # Bibliography
│   └── figures/               # 16 PDF figures ✓
├── experiments/
│   └── exp_jbhi_final.py      # Main experiment script
├── src/
│   ├── training/federated.py  # Sklearn implementation ✓
│   ├── data/loader.py         # Data loading
│   └── ...                    # Other modules
├── results/plots/
│   ├── exp_table1_unified_5seed.csv          ✓
│   ├── exp_external_val_frozen_mimic_to_eicu.csv ✓
│   └── exp_dp_pareto_sweep.csv               ✓
└── data/cache/
    ├── mimic_iv_cohort.csv    # MIMIC-IV data
    ├── eicu_cohort.csv        # eICU raw
    └── eicu_cohort_processed.csv  # eICU processed
```

---

## Data Provenance Statement for Paper

**Add to Acknowledgments or Data Availability section:**

> "MIMIC-IV v3.1 data (55,069 ICU admissions) accessed from PhysioNet on January 1, 2025. eICU Collaborative Research Database (103,463 admissions from 207 hospitals) accessed from PhysioNet on January 1, 2025. All data available at https://physionet.org/ under appropriate data use agreements. Source code and experimental scripts available at [your repository URL]."

---

## Verification Checklist

- [x] Paper compiled successfully (main.pdf exists, 9 pages)
- [x] All figures are PDF format (no PNG)
- [x] Only 3 essential CSV files kept
- [x] All numbers in paper match experimental results
- [x] sklearn implementation restored
- [x] Data provenance documented
- [x] Old experiment files cleaned up
- [x] Repository organized for submission

**Status**: ✅ Ready for IEEE JBHI submission!
