# IEEE JBHI Pre-Submission Checklist

**Project:** Privacy, Robustness, and Cross-Hospital Generalization of Federated ICU Mortality Prediction  
**Target Journal:** IEEE Journal of Biomedical and Health Informatics (JBHI)  
**Current Status:** ⚠️ CODE READY - EXPERIMENTS NEED RE-RUN  
**Last Updated:** 2025-01-01

---

## 🎯 Quick Status

| Task | Status | Priority | Time |
|------|--------|----------|------|
| Code refactoring | ✅ DONE | HIGH | Done |
| Algorithm audit | ✅ DONE | CRITICAL | Done |
| Data restoration | ✅ DONE | CRITICAL | Done |
| Data validation | ⚠️ TODO | CRITICAL | 30 min |
| Re-run experiments | ⚠️ TODO | CRITICAL | 4-6 hrs |
| Verify numbers | ⚠️ TODO | CRITICAL | 2 hrs |
| Update paper | ⚠️ TODO | HIGH | 2-4 hrs |

---

## 📋 Detailed Checklist

### Phase 1: Data Validation (CRITICAL - 30 minutes)

- [ ] **Run validation script**
  ```bash
  python scripts/validate_data_integrity.py
  ```

- [ ] **Verify output shows:**
  - [ ] MIMIC-IV: ~55K rows, mortality 8-12%
  - [ ] eICU: ~103K rows, 207 hospitals
  - [ ] No missing/infinite values
  - [ ] No duplicate IDs
  - [ ] 20+ shared active features

- [ ] **If validation fails:** Investigate data corruption
  - Check git log for restore commit
  - Compare checksums with backup
  - Contact data custodian if needed

**STOP HERE IF VALIDATION FAILS** ⛔

---

### Phase 2: Verify Experiment Parameters (CRITICAL - 1 hour)

- [ ] **Check ROUNDS parameter**
  ```bash
  grep "ROUNDS = " experiments/exp_jbhi_final.py
  ```
  - Paper claims: "ten-round"
  - Code shows: ROUNDS = 5
  - **Action:** Confirm which is correct, update code or paper

- [ ] **Verify random seeds**
  ```bash
  grep "SEEDS = " experiments/exp_jbhi_final.py
  ```
  - Should be: `[42, 123, 456, 789, 1000]`
  - Confirm DP_SEEDS: `[42, 123, 456]`

- [ ] **Check privacy parameters**
  ```python
  # Verify epsilon-sigma pairs
  configs = [
      (0.22, 4.798526),  # Archived value
      (1.0, computed),
      (3.0, computed),
      (8.0, computed),
      (float('inf'), 0.0),
  ]
  ```
  - **Action:** Manually verify ε=0.22 gives σ=4.798526

- [ ] **Confirm output paths**
  ```bash
  ls -d results/plots paper/figures
  ```
  - Both directories must exist

---

### Phase 3: Clean Old Results (IMPORTANT - 5 minutes)

- [ ] **Backup existing results** (optional but recommended)
  ```bash
  mkdir -p results_backup
  cp results/plots/exp_*.csv results_backup/
  cp paper/figures/figure*.pdf results_backup/
  ```

- [ ] **Remove old CSVs to avoid confusion**
  ```bash
  rm results/plots/exp_table1_unified_5seed.csv
  rm results/plots/exp_dp_pareto_sweep.csv
  rm results/plots/exp_external_val_frozen_mimic_to_eicu.csv
  ```

- [ ] **Remove old figures**
  ```bash
  rm paper/figures/figure_dp_pareto.pdf
  ```

---

### Phase 4: Run Experiments (CRITICAL - 4-6 hours)

- [ ] **Start experiment run**
  ```bash
  # Recommended: Use screen or tmux for long run
  screen -S jbhi_experiments
  python experiments/exp_jbhi_final.py 2>&1 | tee experiment_run.log
  ```

- [ ] **Monitor progress**
  - Watch for error messages in log
  - Check intermediate outputs in results/plots/
  - Verify no crashes or exceptions

- [ ] **Expected outputs:**
  - [ ] `exp_external_val_frozen_mimic_to_eicu.csv`
  - [ ] `exp_dp_pareto_sweep.csv`
  - [ ] `exp_table1_unified_5seed.csv`
  - [ ] `figure_dp_pareto.pdf`

- [ ] **Sanity check during run**
  - AUROC values should be 0.75-0.90 (not 0.5 or 1.0)
  - No NaN or infinite values
  - Monotonic improvement not required (FL is noisy)

---

### Phase 5: Verify Numbers Match Paper (CRITICAL - 2 hours)

#### 5.1 Check Abstract Claims

- [ ] **FedAvg vs Centralized**
  ```bash
  # Check exp_table1_unified_5seed.csv
  grep "FedAvg" results/plots/exp_table1_unified_5seed.csv
  grep "Centralized" results/plots/exp_table1_unified_5seed.csv
  ```
  - Paper claims: FedAvg 0.8826 vs Centralized 0.8899
  - **Action:** If different, update paper or investigate

- [ ] **Median external validation**
  ```bash
  grep "Median" results/plots/exp_external_val_frozen_mimic_to_eicu.csv
  ```
  - Paper claims: Median 0.8142 vs Centralized 0.7975
  - **Action:** Verify or update

- [ ] **Mean single-unit model**
  - Paper claims: 0.8676
  - **Action:** Calculate from 7 individual unit results
  - Verify FedAvg exceeds this

#### 5.2 Check Data Statistics

- [ ] **Patient count**
  ```python
  import pandas as pd
  mimic = pd.read_csv('data/cache/mimic_iv_cohort.csv')
  print(f"Unique patients: {mimic['subject_id'].nunique()}")
  ```
  - Paper claims: 65,273
  - **Action:** Update if different

- [ ] **Active predictors**
  ```python
  meta = {'subject_id', 'hadm_id', 'stay_id', 'first_careunit', 'hospital_expire_flag'}
  active = [c for c in mimic.columns if c not in meta and mimic[c].std() > 0]
  print(f"Active predictors: {len(active)}")
  ```
  - Paper claims: 27
  - **Action:** Update if different

- [ ] **eICU admissions and hospitals**
  ```python
  eicu = pd.read_csv('data/cache/eicu_cohort_processed.csv')
  print(f"Admissions: {len(eicu):,}")
  print(f"Hospitals: {eicu['hospitalid'].nunique()}")
  ```
  - Paper claims: 131,517 admissions, 207 hospitals
  - **Action:** Update if different

#### 5.3 Check All Tables and Figures

- [ ] **Table I (Main Results)**
  - Verify all 6 configurations present
  - Check mean ± std formatting
  - Ensure recall@0.39 and precision@0.39 reported

- [ ] **Figure (DP-Privacy Pareto)**
  - Visual inspection: curves look reasonable?
  - Error bars present (3 seeds)
  - Labels clear and readable

- [ ] **External validation table**
  - All 4 models present (Centralized, FedAvg, Median, Krum)
  - MIMIC and eICU AUROC both reported
  - Top-7 hospital range mentioned

---

### Phase 6: Update Paper if Needed (HIGH - 2-4 hours)

- [ ] **If numbers changed:**
  - [ ] Update abstract
  - [ ] Update results section
  - [ ] Update tables
  - [ ] Regenerate LaTeX tables from CSVs
  - [ ] Update figure captions if needed

- [ ] **Remove DRAFT warning**
  ```latex
  % Delete this line from main.tex:
  % \begin{center}\textcolor{red}{\bfseries DRAFT...}\end{center}
  ```

- [ ] **Update acknowledgments section**
  - Mention data sources
  - Credit computing resources
  - Disclose any conflicts of interest

---

### Phase 7: Final Quality Checks (HIGH - 1 hour)

#### 7.1 Statistical Checks

- [ ] **Run statistical validation** (optional but recommended)
  ```bash
  python experiments/exp_statistical_aggregation.py
  ```
  - Generates bootstrap confidence intervals
  - Confirms significance of comparisons

- [ ] **Check for multiple testing**
  - If doing many pairwise comparisons
  - Apply Bonferroni or FDR correction

#### 7.2 Reproducibility

- [ ] **Document software versions**
  ```bash
  pip freeze > requirements_exact.txt
  python --version
  ```

- [ ] **Create reproduction instructions**
  - Add to README.md
  - Include example commands
  - Mention expected runtime

- [ ] **Archive code with DOI** (recommended)
  - Upload to Zenodo or Figshare
  - Link from paper

#### 7.3 Paper Quality

- [ ] **Spell check entire manuscript**
- [ ] **Grammar check (Grammarly, etc.)**
- [ ] **All references formatted correctly**
- [ ] **All figures have captions**
- [ ] **All tables have titles**
- [ ] **Supplementary material prepared** (if any)

---

### Phase 8: Pre-Submission Review (CRITICAL - 2 hours)

- [ ] **Read paper from start to finish**
  - Does abstract match results?
  - Are methods clearly explained?
  - Do conclusions follow from results?

- [ ] **Check figure quality**
  - All figures at least 300 DPI
  - Font sizes readable (≥8pt)
  - No blurry or pixelated images

- [ ] **Verify all claims are supported**
  - Every number has a corresponding CSV row
  - Every claim has citation or result
  - No unsubstantiated statements

- [ ] **Check IEEE JBHI requirements**
  - [ ] Title page with all authors
  - [ ] ORCID IDs for all authors
  - [ ] Abstract ≤ 250 words
  - [ ] Keywords (3-5)
  - [ ] Funding information
  - [ ] IRB/ethics approval statement
  - [ ] Data availability statement

---

### Phase 9: Technical Submission Prep (MEDIUM - 1 hour)

- [ ] **Generate submission PDF**
  ```bash
  cd paper
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex
  ```

- [ ] **Check PDF quality**
  - [ ] All figures appear correctly
  - [ ] No broken references
  - [ ] Page numbers correct
  - [ ] Fonts embedded

- [ ] **Prepare supplementary files**
  - [ ] High-resolution figures (separate)
  - [ ] Source code archive
  - [ ] Data dictionary
  - [ ] README for reproduction

- [ ] **Create cover letter**
  - Explain novelty
  - Suggest reviewers
  - Declare conflicts of interest

---

## 🚨 STOP CONDITIONS

**DO NOT SUBMIT IF:**

1. ❌ Data validation fails
2. ❌ Experiments crash or produce NaN values
3. ❌ Numbers don't match paper claims (and can't explain why)
4. ❌ Figures are missing or corrupted
5. ❌ Any "DRAFT" or "TODO" remains in manuscript
6. ❌ Statistical tests show non-significant results for key claims
7. ❌ Can't reproduce a result within reasonable variance

**IF ANY STOP CONDITION:** Investigate and fix before proceeding.

---

## ✅ FINAL SIGN-OFF

When all above items are checked, answer:

1. **Have you personally verified every number in the abstract?** ☐ Yes / ☐ No
2. **Can you reproduce all figures from scratch?** ☐ Yes / ☐ No
3. **Are you confident in the data integrity?** ☐ Yes / ☐ No
4. **Have all co-authors reviewed and approved?** ☐ Yes / ☐ No
5. **Is the code archived with a DOI?** ☐ Yes / ☐ No
6. **Are you ready for reviewer scrutiny?** ☐ Yes / ☐ No

**If all YES:** You are ready to submit! 🎉

**If any NO:** Address those items first.

---

## 📞 Emergency Contacts

**If you discover a critical issue:**

1. Don't panic - most issues are fixable
2. Check AUDIT_REPORT.md for guidance
3. Review git history for recent changes
4. Consider rolling back to known-good commit
5. Reach out to co-authors for input

**Common Issues:**

- **Experiments crash:** Check data integrity, reduce batch size
- **Numbers don't match:** Verify random seeds, check for data shuffle
- **Figures missing:** Check output paths, verify matplotlib version
- **LaTeX errors:** Check package versions, try different compiler

---

## 📚 Reference Documents

1. **AUDIT_REPORT.md** - Comprehensive algorithm and data analysis
2. **REFACTORING_COMPLETE.md** - Code quality improvements
3. **scripts/validate_data_integrity.py** - Automated data checks
4. **experiments/exp_jbhi_final.py** - Main experiment script
5. **paper/main.tex** - Manuscript source

---

## 🎓 Lessons Learned

**For Future Projects:**

1. ✅ Keep data in version control (with LFS for large files)
2. ✅ Run experiments continuously, not just at end
3. ✅ Automate number extraction from CSVs to LaTeX
4. ✅ Write paper and code in parallel
5. ✅ Test reproducibility on different machines

---

**Good luck with your submission!** 🚀

Remember: Your code is excellent. The work is solid. Just verify the data and numbers, and you'll have a strong submission.

