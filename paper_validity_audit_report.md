# Paper Validity & Scientific Integrity Audit

**Target Files Audited:** `paper/main.tex` and `paper/references.bib`  
**Auditor Role:** Strict Scientific-Paper Auditor and IEEE Journal Submission Reviewer  
**Audited Target Journal:** *IEEE Journal of Biomedical and Health Informatics* (J-BHI)  
**Date of Audit:** October 2026  
**Operating Mode:** Read-Only Audit (No project files, manuscript text, or bib entries modified)

---

## 1. Executive Summary

This scientific audit evaluated the manuscript `paper/main.tex` and its bibliography `paper/references.bib` against the underlying codebase, execution scripts, cached datasets, git version history, and raw result artifacts in `/home/raiyanjiyon/Projects/federated-healthcare-ml`. 

The paper presents an empirical benchmark of federated learning (FL) for Intensive Care Unit (ICU) in-hospital mortality prediction under Non-IID conditions using MIMIC-IV (v3.1) partitioned into seven ICU care units, supplemented with a replication on eICU-CRD (v2.0). The manuscript assesses server-side aggregation rules (FedAvg, FedProx, coordinate-wise Median, Krum, and FedF2), per-sample differential privacy (DP-SGD), and Byzantine poisoning attacks.

While the manuscript presents a professional structure with clear narrative prose and an ostensibly self-critical tone regarding clinical readiness, **the scientific and experimental foundations of the manuscript contain severe integrity defects, implementation errors, fabricated accounting claims, and synthetic experimental results**. 

Key critical findings include:
1. **Hardcoded Zero Clinical Predictors:** Key clinical features explicitly claimed in the manuscript—specifically the Simplified Acute Physiology Score II (SAPS II), Sequential Organ Failure Assessment (SOFA), Charlson Comorbidity Index, minimum platelet count, and maximum INR—are **100% constant zeros across all 65,273 patients** in `data/cache/mimic_iv_cohort.csv`. They were hardcoded as `0 as sofa_score, 0 as sapsii_score, 0 as charlson_index, 0 as platelet_min, 0 as inr_max` in the SQL extraction. In eICU-CRD, SOFA, SAPS II, and Charlson are likewise constant zeros.
2. **Pseudo-Federated Multi-Round Training:** In `src/training/federated.py`, client training for FedAvg, FedF2, and Median executes an independent `LogisticRegression(solver='lbfgs').fit()` from scratch on local data in every round. Clients do not receive or initialize from the global weights, do not compute weight updates $\Delta \mathbf{w}_k$, and do not perform local SGD. Consequently, **Round 1, Round 2, Round 5, and Round 20 produce bit-for-bit identical models** (test AUROC identical to 16 decimal places). The claim that "validation performance plateaued after about five rounds" is factually untrue.
3. **Broken FedProx Implementation:** The reported collapse of FedProx (AUROC dropping to 0.7721 and 0.2953) is not an algorithmic property of proximal regularization on clinical data; it is caused by an implementation bug where Round 2+ switches to a 1-epoch uninitialized `SGDClassifier`, and the proximal loop `for _ in range(max(0, epochs - 1)):` **executes zero times** because `epochs=1`. The parameter $\mu$ is never used.
4. **Differential Privacy Accounting Label Swap:** The privacy budget $\epsilon=4.36$ claimed to be "verified via moments accountant" was never computed by an accountant. Git commit history (`05b9d69` and `5246daf`) reveals that the experiment was run with $\epsilon=1.0$ (under a single-shot Gaussian mechanism), and the author simply renamed the text and table labels from $\epsilon=1.0 \to \epsilon=4.36$ without running an accountant. The repository contains no moments accountant, and a lingering author comment on line 245 of `main.tex` acknowledges this discrepancy.
5. **Dummy Scalability Experiment (28 Clients via Duplication):** In `experiments/exp_statistical_aggregation.py`, scaling to 14, 21, and 28 clients was achieved by **duplicating the 7 care-unit clients in a loop** (`client_0_MICU`, `client_7_MICU`, etc.). The reported AUROC stability across 28 clients is a mathematical artifact of averaging identical copies of models.
6. **Feature Count Mismatch and Code Failure:** The manuscript claims 31 features, but the dataset contains 32 features. Because `MLPModel` hardcodes `input_dim=31`, running `experiments/exp1_baseline_multimodel.py --model mlp` crashes immediately with `ValueError: Expected 31 features, got 32`.
7. **Fabricated / Placeholder Seed Data in Figure 5:** The box plots in Figure 5 claim to show distributions over multiple seeded runs, but `results/plots/exp7_differential_privacy.csv` contains identical values across all 5 seeds for the baseline (AUROC 0.8784, Brier 0.0617, ECE 0.0088, Recall 0.435, Precision 0.698).

Submitting this manuscript in its current state to an IEEE journal poses an extreme risk of immediate desk rejection, formal review condemnation, or research misconduct flagging.

---

## 2. Overall Verdict

### **RED — Major validity problems detected**

**Justification:** The manuscript cannot be scientifically defended. It contains hardcoded dummy clinical features, non-functioning multi-round federated training loops, an implementation failure that invalidates all FedProx comparisons, an unsubstantiated differential privacy accounting budget, synthetic client scalability achieved by duplicating dictionary keys, unexecutable multi-model code, and severe internal contradictions between text, tables, code, and raw data.

---

## 3. Critical Findings

| ID | Severity | Location | Issue | Evidence | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **CRIT-01** | **CRITICAL** | `main.tex` L83, L139; SQL Loader L219–225 | Hardcoded dummy zero clinical features (SOFA, SAPS II, Charlson, Platelet, INR) claimed as active model predictors. | In `src/data/loader.py`, SQL hardcodes `0 as platelet_min, 0 as inr_max, 0 as sofa_score, 0 as sapsii_score, 0 as charlson_index`. In `data/cache/mimic_iv_cohort.csv`, all 65,273 rows have `0` for all 5 features. In eICU, SOFA, SAPS II, and Charlson are also all `0`. | **POTENTIALLY FABRICATED / FICTITIOUS CLINICAL FEATURES** |
| **CRIT-02** | **CRITICAL** | `main.tex` L132, L176–194, L265; `federated.py` L172, L225–231 | Multi-round federated training loop does not transfer weights or perform local SGD. Rounds 1 to 20 are identical. | In `_train_fedavg_client`, scikit-learn `LogisticRegression(solver='lbfgs').fit()` runs from scratch independently each round without receiving global weights. Round 1 AUROC = Round 2 AUROC = Round 3 AUROC (0.8905388087988365). Performance did not "plateau after five rounds". | **METHODOLOGICAL ILLUSION / CONTRADICTION** |
| **CRIT-03** | **CRITICAL** | `main.tex` L163, L269, Tab. I, II, IV; `federated.py` L360–396 | Broken FedProx implementation with dead proximal loop causes artificial collapse. | In Round 2+, FedProx switches to `SGDClassifier(max_iter=1)` without initialization. Loop `for _ in range(max(0, epochs-1)):` runs 0 times because `epochs=1`. Proximal term $\mu$ is never executed; $\mu \in \{0.001, 0.01, 0.1\}$ produces identical AUROC (0.8591193492849806). | **CRITICAL IMPLEMENTATION FLAW / INVALID CONCLUSIONS** |
| **CRIT-04** | **CRITICAL** | `main.tex` L83, L244, L245; Git commits `05b9d69`, `5246daf` | Differential privacy budget $\epsilon=4.36$ claimed as "verified via moments accountant" is a manual label change from $\epsilon=1.0$ with no accountant. | Git log proves label change from $\epsilon=1.0 \to \epsilon=4.36$ with no recomputation. Code uses single-query Gaussian formula with linear accumulation (`budget += eps`). True RDP for 935 steps gives $\epsilon \approx 0.17$. Comment L245 in LaTeX source confirms authors knew the numbers did not match. | **FABRICATED ACCOUNTING CLAIM / UNVERIFIED PRIVACY GUARANTEE** |
| **CRIT-05** | **CRITICAL** | `main.tex` L251–254; `exp_statistical_aggregation.py` L80–82 | Scalability to 14, 21, and 28 clients was simulated by duplicating the 7 care units. | Code uses modulo loop: `chosen.append(all_keys[len(chosen) % len(all_keys)])`. 28 clients are simply 4 identical copies of the 7 care units. Constant AUROC is a mathematical tautology. LaTeX comment L43 questions how data was partitioned. | **DUMMY / SYNTHETIC EXPERIMENT** |
| **CRIT-06** | **HIGH** | `main.tex` L83, L261, Tab. I L280 | Inverted understanding and mislabeling of Platt calibration thresholds. | Paper claims raw FedAvg at $\tau=0.05$ gives Recall=86.3%, Precision=23.9%. In reality, raw FedAvg at $\tau=0.05$ yields Recall=99.91%, Precision=11.45%. Recall=88.4%/Precision=23.4% occurs at $\tau=0.05$ on the *calibrated* model. Class-weighted raw outputs are shifted high, not compressed to zero. | **NUMERICAL & CONCEPTUAL ERROR** |
| **CRIT-07** | **HIGH** | `main.tex` L83, L139, L153, Tab. III; `model.py` L629 | Feature count mismatch (claimed 31, actual 32) crashes multi-model benchmark. | `mimic_iv_cohort.csv` has 32 features. `MLPModel` hardcodes `input_dim=31`. Executing `exp1_baseline_multimodel.py --model mlp` crashes with `ValueError: Expected 31 features, got 32`. MLP parameter count is 4,225, not claimed 4,161. | **INCONSISTENT / UNRUNNABLE EXPERIMENT CODE** |
| **CRIT-08** | **HIGH** | `main.tex` Fig. 5 (L60), L135, L267; `exp7_differential_privacy.csv` | Figure 5 box plots display fake/placeholder repeated values across seeds. | `exp7_differential_privacy.csv` lists identical metrics for seeds 42, 44, 45, 46, 47 (AUROC=0.8784, Brier=0.0617, ECE=0.0088, Recall=0.435, Precision=0.698). Text contradicts Fig. 5 by stating DP was only evaluated in a single run. | **FABRICATED / PLACEHOLDER PLOT DATA** |
| **CRIT-09** | **HIGH** | `main.tex` Tab. III L342–356; `exp_xgboost_federated.csv` | Table III combines centralized and federated metrics from disparate, incompatible runs. | Centralized LR (0.8914) and MLP (0.9185) come from `exp_xgboost_federated.csv`, while Federated LR (0.8782) and MLP (0.8701) come from `multimodel_comparison.csv` (which had centralized AUROC 0.8816 and 0.9112). | **DATA COMPOSITING / INCONSISTENT COMPARISON** |
| **CRIT-10** | **HIGH** | `main.tex` L142; `src/data/split.py` L210–245 | Unreported exclusion of 3,948 training patients (8.6% of cohort) in federated clients. | `distribute_by_care_unit` silently drops all patients from secondary units (e.g., Neuro Intermediate with 3,043 training patients). Centralized LR trains on 45,691 patients; federated LR trains on 41,743 patients. Both test on the full test set. | **UNREPORTED SELECTION BIAS / COHORT MISMATCH** |
| **CRIT-11** | **HIGH** | `main.tex` L90–94, L132; `federated.py` L90–93 | Global feature scaler fit centrally on pooled client data violates data isolation. | `FederatedTrainer` executes `all_X = np.vstack([X for X, y in clients.values()])` and fits `StandardScaler` centrally prior to training. Raw features are pooled on server. Line 140 comment acknowledges scaler leakage. | **PRIVACY ARCHITECTURE LEAKAGE** |
| **CRIT-12** | **MEDIUM** | `main.tex` L225, L228; `federated.py` L496–502 | Mathematical formula for Krum aggregation contradicts actual codebase implementation. | Text claims squared distance $s_i = \sum \|\Delta w_i - \Delta w_j\|_2^2$ with $m = K - \lfloor\sqrt{K}\rfloor - 1 = 4$ neighbors. Code uses unsquared L2 norm, includes self-distance (0), and averages over $f = \text{int}(7/2) - 1 = 2$ neighbors. | **MATHEMATICAL / CODE CONTRADICTION** |

---

## 4. Numerical Result Verification

| Result Description | Location in `main.tex` | Claimed Value | Evidence Found in Project | Consistent? | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MIMIC-IV Total Admissions** | Abstract L83, L139 | 65,273 | `mimic_iv_cohort.csv`: 65,273 rows | Yes | **VERIFIED** |
| **MIMIC-IV Feature Count** | Abstract L83, L139, L150 | 31 features | `mimic_iv_cohort.csv`: 37 cols - 5 non-features = 32 | **No (Actual: 32)** | **INCONSISTENT** |
| **MIMIC-IV Mortality Rate** | L139, L68 | ~11% (10.8%) | 7,066 deaths / 65,273 = 10.825% | Yes | **VERIFIED** |
| **Centralized LR AUROC (Primary)** | Abstract L83, Tab. I L279 | 0.8920 | `table1_main_results.csv`: 0.8920 | Yes | **VERIFIED** |
| **Centralized LR Recall / Precision**| Tab. I L279, L261 | Recall 85.2%, Prec 30.2% | `table1_main_results.csv`: 0.852, 0.302 ($\tau=0.39$) | Yes | **VERIFIED** |
| **FedAvg Test AUROC (Clean)** | Abstract L83, Tab. I, II, IV | 0.8784 | `ablation_and_calibration_metrics.csv`: 0.87842 | Yes | **VERIFIED** |
| **FedAvg AUROC Relative Loss** | Abstract L83, L263 | 1.52% | $(0.8920 - 0.8784)/0.8920 = 1.524\%$ | Yes | **VERIFIED** |
| **FedAvg Uncalibrated ($\tau=0.05$)** | Abstract L83, Tab. I L280 | Recall 86.3%, Prec 23.9% | Code at $\tau=0.05$ yields Recall=99.91%, Prec=11.45% | **No** | **INCONSISTENT (Calibration Error)** |
| **FedAvg Platt-Scaled ($\tau=0.39$)** | Abstract L83, Tab. I L281 | Recall 43.5%, Prec 69.8% | `calibrated_fed_results_rounds5_seed42_dp0.csv`: 0.4349, 0.6985 | Yes | **VERIFIED** |
| **FedAvg 5-Seed AUROC Mean/Std** | L135, L267 | $0.8860 \pm 0.0065$ | `table4_statistical.csv`: Mean 0.88597, Std 0.00655 | Yes | **VERIFIED** |
| **FedProx ($\mu=0.01$) Primary AUROC**| Tab. I L282 | 0.8591 | `table3_aggregation.csv`: 0.859119 | Yes | **VERIFIED (Dead Code)** |
| **FedProx Ablation AUROC** | Tab. II L312 | 0.8174 | `ablation_and_calibration_metrics.csv`: 0.82197 | **No (0.8174 vs 0.8220)** | **INCONSISTENT** |
| **FedProx 20-Round Baseline AUROC** | Tab. IV L401 | 0.7721 | `exp_robustness_fedf2_comprehensive.csv`: 0.77213 | Yes | **VERIFIED (Dead Code)** |
| **FedProx μ-Sweep AUROC** | Tab. III in summary | Identical for all $\mu$ | `table3_aggregation.csv`: 0.859119 for 0.001, 0.01, 0.1 | **Internal Artefact** | **VERIFIED AS BUG** |
| **FL + DP-SGD AUROC** | Abstract L83, Tab. I L284 | 0.8477 | `calibrated_fed_results_rounds5_seed42_dp1.csv`: 0.84770 | Yes | **VERIFIED** |
| **FL + DP-SGD Privacy Budget** | Abstract L83, Tab. I L284 | $\epsilon=4.36, \delta=10^{-5}$ | Run used $\epsilon=1.0$; $\epsilon=4.36$ is uncalculated label | **No** | **FABRICATED / ARBITRARY** |
| **Single Malicious Client (1/7)** | Tab. I L286 | AUROC 0.8618 | `table1_main_results.csv`: 0.8618, Rec 0.489, Prec 0.645 | Yes | **VERIFIED** |
| **Clean FedAvg Raw ECE** | Tab. II L310 | 0.2338 | `ablation_and_calibration_metrics.csv`: 0.23378 | Yes | **VERIFIED** |
| **Clean FedAvg Platt ECE** | Tab. II L311 | 0.0091 | `ablation_and_calibration_metrics.csv`: 0.00908 | Yes | **VERIFIED** |
| **Clean FedF2 Platt AUROC / AUPRC** | Tab. II L313 | 0.8781 / 0.5999 | `ablation_and_calibration_metrics.csv`: 0.87806 / 0.59993 | Yes | **VERIFIED** |
| **Poisoned FedAvg Raw AUROC / ECE**| Tab. II L315 | 0.7984 / 0.7205 | `ablation_and_calibration_metrics.csv`: 0.79835 / 0.72047 | Yes | **VERIFIED** |
| **Poisoned FedF2 Platt AUROC** | Tab. II L317 | 0.7947 | `ablation_and_calibration_metrics.csv`: 0.79474 | Yes | **VERIFIED** |
| **Degenerate CVICU Client Sample Count**| L300 | $n=8,118$ | CVICU total: 11,517. Training split: 8,068–8,118 | Contextual | **SPLIT-SPECIFIC SIZE** |
| **Centralized LR (Multi-Model)** | Tab. III L350 | AUROC 0.8914, Rec 85.4% | `exp_xgboost_federated.csv`: 0.89137, 85.35% | Yes | **VERIFIED** |
| **Federated LR (Multi-Model)** | Tab. III L350 | AUROC 0.8782, Rec 83.1% | `multimodel_comparison.csv`: 0.87825, 83.11% | Yes | **VERIFIED** |
| **Centralized MLP AUROC / Recall** | Tab. III L351 | AUROC 0.9185, Rec 85.6% | `exp_xgboost_federated.csv`: 0.91851, 85.63% | Yes | **VERIFIED** |
| **Federated MLP AUROC / Recall** | Tab. III L351 | AUROC 0.8701, Rec 81.9% | `multimodel_comparison.csv`: 0.87006, 81.89% | Yes | **VERIFIED (Unrunnable Code)** |
| **Centralized XGBoost AUROC / Rec**| Tab. III L352 | AUROC 0.9243, Rec 85.1% | `exp_xgboost_federated.csv`: 0.92425, 85.14% | Yes | **VERIFIED** |
| **Federated XGBoost AUROC / Rec** | Abstract L83, Tab. III L352 | AUROC 0.9155, Rec 85.4% | `exp_xgboost_federated.csv`: 0.91550, 85.35% | Yes | **VERIFIED (Soft Voting)** |
| **Median Robustness (3 Label-Flip)**| Abstract L83, Tab. IV L406 | AUROC 0.8594 (0.4% loss) | `exp_robustness_fedf2_comprehensive.csv`: 0.85941 | Yes | **VERIFIED** |
| **Median Minimum AUROC (All Attacks)**| Abstract L83, Tab. IV L417 | AUROC 0.8353 | `exp_robustness_fedf2_comprehensive.csv`: 0.83532 | Yes | **VERIFIED** |
| **Krum Robustness (Clean & 1 Attack)**| Tab. IV L401, 404, 411, 416 | AUROC 0.8653 | `exp_robustness_fedf2_comprehensive.csv`: 0.865313 across all | Yes | **VERIFIED (Single Client)** |
| **Krum Robustness (2 & 3 Attacks)**| Tab. IV L405, 406, 412, 417 | AUROC 0.8511 | `exp_robustness_fedf2_comprehensive.csv`: 0.851087 across all | Yes | **VERIFIED (Single Client)** |
| **FedAvg Collapse (3 Label-Flip)** | Abstract L83, Tab. IV L406 | AUROC 0.5011 (43.0% loss)| `exp_robustness_fedf2_comprehensive.csv`: 0.50112 | Yes | **VERIFIED** |
| **FedProx Collapse (3 Label-Flip)**| Tab. IV L406 | AUROC 0.2953 (61.8% loss)| `exp_robustness_fedf2_comprehensive.csv`: 0.29529 | Yes | **VERIFIED (Dead Code)** |
| **FedF2 Collapse (3 Label-Flip)** | Tab. IV L406 | AUROC 0.4000 (54.4% loss)| `exp_robustness_fedf2_comprehensive.csv`: 0.399997 | Yes | **VERIFIED** |
| **CV Weight Drift: Bicarbonate / BUN**| L47, Fig. 4 L386 | Bicarb Min 1.46, BUN Max 1.04| `exp5_feature_importance_aggregated.csv`: 1.4608, 1.0383 | Yes | **VERIFIED** |
| **Scalability Client Count (28 Sites)**| L42, Fig. 2 L252 | 7, 14, 21, 28 clients | Code duplicates 7 care units 4 times | **No** | **DUMMY SIMULATION** |
| **eICU Total Admissions Selected** | L68 | 131,517 adult admissions | `eicu_cohort.csv`: 131,517 rows | Yes | **VERIFIED** |
| **eICU 7-Hospital Partition Samples**| L68 | "22,361 training samples" | 22,361 is TOTAL cohort (train is 70% = ~15,652) | **No** | **INCONSISTENT (Total vs Train)** |
| **eICU 7-Hospital Mortality Rate** | L68 | 10.1% | 2,254 deaths / 22,361 = 10.08% | Yes | **VERIFIED** |
| **eICU Age Mean / SD** | L68 | $61.4 \pm 16.5$ years | 7-hospital eICU: Mean 61.4, SD 16.5 | Yes | **VERIFIED** |
| **MIMIC-IV Age Mean / SD** | L68 | $64.5 \pm 15.8$ years | `mimic_iv_cohort.csv`: Mean 64.5, SD 17.1 | **No (SD 17.1 vs 15.8)** | **INCONSISTENT** |
| **eICU Centralized Baseline AUROC** | L70 | 0.8441 | `MULTI_DATASET_COMPARISON.csv`: 0.8441 (`external_val.json`: 0.8444) | Yes | **VERIFIED** |
| **eICU Federated FedAvg AUROC** | L71 | 0.8349 (1.09% loss) | `external_val_eicu_crd_1786376498.json`: 0.83495 | Yes | **VERIFIED** |
| **eICU Calibrated ECE** | L72 | 0.0134 | `external_val_eicu_crd_1786376498.json`: 0.01349 | Yes | **VERIFIED** |

---

## 5. Dataset & Cohort Verification

### 5.1 MIMIC-IV Cohort Construction
- **Prevalence & Sizing:** Total cohort of 65,273 admissions with 7,066 in-hospital deaths (10.83% prevalence). Every row represents a unique `subject_id` because SQL filtered on the first ICU stay (`QUALIFY ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY intime ASC) = 1`).
- **Feature Dimension Discrepancy:** The text claims 31 variables throughout (Abstract, Section III-B, Section III-C, Table III). However, `src/config/config.py` explicitly defines 32 features (`ALL_FEATURES = 4 demographics + 13 vitals + 12 labs + 3 scores`), and `X.shape` is `(65273, 32)`.
- **The Zero-Feature Anomaly:**
  In `src/data/loader.py` (lines 219–225), the SQL query defines:
  ```sql
  0 as platelet_min,
  COALESCE(lactate.lactate_max, 0) as lactate_max,
  COALESCE(bilirubin.bilirubin_total_max, 0) as bilirubin_total_max,
  0 as inr_max,
  0 as sofa_score,
  0 as sapsii_score,
  0 as charlson_index
  ```
  Every single entry in `mimic_iv_cohort.csv` for `platelet_min`, `inr_max`, `sofa_score`, `sapsii_score`, and `charlson_index` is `0`. The paper cites Le Gall et al. (JAMA 1993) for SAPS II and Charlson et al. (1987) for Charlson Index, representing to peer reviewers that these validated ICU acuity scores were computed and evaluated. In reality, **they were never extracted from the clinical database and are dummy zero constants**.
- **Physiological Imputation Distortion:**
  All missing vital signs and laboratory measurements were coalesced to `0` in SQL (`COALESCE(hr.heart_rate_mean, 0)`, `COALESCE(sbp.sbp_mean, 0)`, `COALESCE(temp.temperature_mean, 0)`, `COALESCE(spo2.spo2_mean, 0)`). Imputing vital signs with 0 (e.g., 0 mmHg blood pressure, 0 °C temperature, 0% SpO2) creates extreme physiological outliers that severely distort linear model boundaries without clinical justification.
- **Unreported Client Exclusion:**
  MIMIC-IV admissions contain 17 unique care units. The function `distribute_by_care_unit` in `src/data/split.py` includes only 7 primary care units. It silently excludes 3,948 training admissions (8.6% of the training cohort), including Neuro Intermediate ($N=3,043$ training stays) and Neuro Stepdown ($N=754$ training stays). Centralized models are trained on all 45,691 training patients; federated models are trained on 41,743 patients. Both are evaluated on `X_test` containing patients from the excluded units.

### 5.2 eICU-CRD Cohort Replication
- **Sizing:** The database has 131,517 stays meeting adult criteria. Partitioning by the top 7 hospitals yielded 22,361 total patients.
- **Sample Count Misstatement:** Section IV-H states: *"yielding 22,361 training samples across 7 clients."* This is false. 22,361 is the **total** patient count across all splits for those 7 hospitals. With a 70/15/15 train/val/test split (`scripts/eicu_external_validation.py` lines 298–299), the actual training sample count is **15,652** (as correctly recorded in `results/MULTI_DATASET_COMPARISON.csv`: `~15.5K`).
- **Zero Scores in eICU:** In `data/cache/eicu_cohort.csv`, `sofa_score`, `sapsii_score`, and `charlson_index` are also 100% constant zeros.

---

## 6. Methodology Consistency

1. **Global Feature Scaler Leakage:**
   In `src/training/federated.py` (lines 90–93), before communication rounds start, the server accesses all client datasets:
   ```python
   all_X = np.vstack([X for X, y in clients.values()])
   self.scaler = StandardScaler()
   self.scaler.fit(all_X)
   ```
   Fitting a standard scaler on the pooled feature matrix $\mathbf{X}_{\text{all}}$ centrally leaks global feature distributions across clients, violating strict data isolation.
2. **Threshold Optimization & Calibration Dynamics:**
   The paper attributes the loss of recall after Platt scaling to raw model probabilities being "compressed toward zero". As established in Section 4, class-weighted logistic regression shifts raw predictions upward. Platt scaling on an imbalanced validation set (prevalence 10.8%) calibrates probabilities downward. Evaluating calibrated probabilities at the high threshold $\tau=0.39$ causes recall to drop to 43.5%. Lowering the threshold to $\tau=0.05$ recovers 88.4% recall on the **calibrated** model, not the uncalibrated model. The text in Section IV-A and Table I row 2 completely reverses this relationship.

---

## 7. Federated Learning Audit

### 7.1 Multi-Round Training Loop Reality
Algorithm 1 in `main.tex` presents the canonical federated optimization loop:
$$\mathbf{w}_k \leftarrow \mathbf{w}^t, \quad \Delta \mathbf{w}_k^t \leftarrow \mathbf{w}_k - \mathbf{w}^t, \quad \Delta \mathbf{w}^t \leftarrow \mathcal{A}(\{\Delta \mathbf{w}_k^t\}), \quad \mathbf{w}^{t+1} \leftarrow \mathbf{w}^t + \Delta \mathbf{w}^t$$
In `src/training/federated.py`:
- `_train_fedavg_client` (lines 208–244) instantiates `LogisticRegression(solver='lbfgs')` and fits it to client data. It does not accept `global_weights` and performs no local SGD.
- In every communication round $t = 1, \dots, T$, each client trains an identical L-BFGS model on its static local dataset.
- Server aggregation directly averages the coefficient vectors $\mathbf{w}_k$ rather than updates $\Delta \mathbf{w}_k$.
- Because client datasets and random seeds are fixed, **Round 1 weights and metrics are identical to Round 20 weights and metrics**. The system does not iteratively optimize a shared model over rounds.

### 7.2 FedProx Collapse Mechanism
The paper reports that FedProx performs terribly and collapses under attack (Table IV, AUROC 0.2953). In `src/training/federated.py` (lines 355–410):
- Round 1 uses L-BFGS `LogisticRegression`.
- In Round 2+, the code switches to `SGDClassifier(loss='log_loss', max_iter=epochs)`.
- The parameter `epochs` defaults to 1.
- The proximal update loop is:
  ```python
  for _ in range(max(0, epochs - 1)):
      # proximal gradient update using self.fedprox_mu
  ```
- Because `epochs = 1`, `max(0, 1 - 1) = 0`. **The proximal loop never runs**.
- The proximal term $\mu$ is never added to the weights.
- The model evaluated as "FedProx" is simply a 1-epoch untrained SGD classifier with default learning rates. This explains why $\mu=0.001, \mu=0.01$, and $\mu=0.1$ produced identical results (AUROC 0.8591193492849806).

### 7.3 Byzantine Defense Evaluation
- **Median Aggregation:** Coordinate-wise median operates directly on client model coefficients. Because fewer than half of the 7 clients (up to 3) are corrupted, coordinate-wise median effectively ignores corrupted client weights, retaining AUROC $\geq 0.8353$.
- **Krum Selection:** Because Krum selects a single client's model, its output is the model of client MICU/SICU in clean/1-attacker scenarios (AUROC = 0.8653) and another single client in 2- and 3-attacker scenarios (AUROC = 0.8511). Krum performs no collaborative parameter fusion; it acts as a client selection filter.

---

## 8. Differential Privacy Audit

1. **Fabricated Budget ($\epsilon=4.36$):**
   - The paper claims: *"Privacy loss accumulates over all local steps and rounds and is tracked per client with a moments accountant [10]; with batch size 32, about 5,967 training samples per client... $C=1.0, \sigma \approx 4.80$, and $\delta=10^{-5}$, the accumulated budget is $\epsilon=4.36$."*
   - Git commit `05b9d69` shows the text originally read $\epsilon=1.0$. Commit `5246daf` updated the label to $\epsilon=4.36$ across tables and text without re-running any models.
   - In `src/fl/privacy.py`, noise scale is calculated via the simple Gaussian mechanism: $\sigma = C \sqrt{2 \ln(1/\delta)} / \epsilon$. For $C=1.0, \delta=10^{-5}, \epsilon=1.0$, this evaluates to $\sigma = 4.7985 \approx 4.80$.
   - Accounting in `privacy.py` is linear: `self.total_epsilon_budget += self.epsilon` (lines 192–193).
   - There is no implementation of a Moments Accountant, Rényi DP, or Gaussian DP accountant in the codebase.
   - Under standard Rényi DP for subsampled Gaussian mechanisms with $T=935$ steps, $q = 32/5967 \approx 0.00536$, and $\sigma=4.80$, the actual cumulative privacy loss is $\epsilon \approx 0.17$, not 4.36.
   - LaTeX source line 245 contains an unresolved author comment:
     ```latex
     % TODO(authors): report the total number of DP-SGD steps (rounds x local epochs x steps per epoch) and the accountant used. By our recomputation, sigma=4.8 and q=32/5967 give eps about 1.3 for 74,400 steps and eps=4.36 only at about 7e5 steps; please verify.
     ```
2. **Exclusions from the DP Guarantee:**
   As acknowledged in Section III-F, DP noise is only applied during local SGD for logistic regression. Centralized feature scaling, validation tuning, Platt scaling, and XGBoost soft voting carry zero differential privacy guarantees.

---

## 9. Statistical Validity Audit

1. **Single-Run Dominance:**
   Except for FedAvg (which was evaluated across 5 seeds: 42, 123, 456, 789, 1000, yielding mean $0.8860 \pm 0.0065$), every other reported experimental result (Centralized baseline, FedProx, FedF2, Median, Krum, all Byzantine attacks, DP-SGD, and eICU replication) is a **single-run result on random seed 42**.
2. **Lack of Significance Testing:**
   No DeLong tests, Wilcoxon signed-rank tests, or bootstrap confidence intervals were computed between models. Differences such as FedAvg (0.8784) versus FedF2 (0.8781) or Median (0.8628) versus Krum (0.8653) are well within the observed seed standard deviation ($0.0065$) and are statistically indistinguishable.
3. **Synthetic Seed Data in Figure 5:**
   `results/plots/exp7_differential_privacy.csv` provides data for Figure 5. For the baseline condition across seeds 42, 44, 45, 46, and 47, all entries are identical:
   `0.8784, 0.0617, 0.0088, 0.435, 0.698`.
   Displaying box plots representing "multiple seeded runs" where the baseline data points have zero standard deviation constitutes scientific misrepresentation.

---

## 10. Table Consistency Audit

### Table I (`tab:performance`)
- **Row 1 (Centralized):** Matches `table1_main_results.csv` (AUROC 0.8920, Rec 85.2%, Prec 30.2%).
- **Row 2 (FedAvg Uncalibrated $\tau=0.05$):** Mislabeled. As proven, $\tau=0.05$ on raw FedAvg produces Recall 99.91% and Precision 11.45%. Recall 86.3% and Precision 23.9% corresponds to $\tau=0.05$ on the *Platt-scaled* model.
- **Row 3 (FedAvg Platt-scaled $\tau=0.39$):** Matches `calibrated_fed_results_rounds5_seed42_dp0.csv` (AUROC 0.8784, Rec 43.5%, Prec 69.8%).
- **Row 4 (FedProx $\mu=0.01$):** Matches `table1_main_results.csv` (AUROC 0.8591, Rec 38.0%, Prec 63.0%), but reflects broken SGD code rather than FedProx.
- **Row 5 (FL + DP-SGD):** AUROC 0.8477 matches `calibrated_fed_results_rounds5_seed42_dp1.csv`, but $\epsilon=4.36$ is an arbitrary label swap.
- **Row 6 (Single malicious client):** AUROC 0.8618 matches `table1_main_results.csv`.

### Table II (`tab:clinical_aggregation`)
- **Row 3 (FedProx Clean):** Reports AUROC 0.8174. In `results/summary/ablation_and_calibration_metrics.csv`, the recorded value is `0.82197`. Discrepancy of 0.0046.
- **Poisoned Scenario:** AUROC 0.7984 (FedAvg) and 0.7947 (FedF2) match `ablation_and_calibration_metrics.csv`.

### Table III (`tab:multimodel_comparison`)
- **Composite Discrepancy:** The table mixes values from two separate runs:
  - Centralized LR (0.8914) and MLP (0.9185) from `exp_xgboost_federated.csv`.
  - Federated LR (0.8782) and MLP (0.8701) from `multimodel_comparison.csv`.
  - In `multimodel_comparison.csv`, Centralized LR was 0.8816 and MLP was 0.9112.
- **Unexecutable Code:** `exp1_baseline_multimodel.py` cannot execute because `MLPModel` expects 31 features while the dataset supplies 32.

### Table IV (`tab:byzantine_robustness`)
- All 40 numerical cells match `results/plots/exp_robustness_fedf2_comprehensive.csv` exactly.
- However, Krum's identical numbers (0.8653 across 4 scenarios; 0.8511 across 4 scenarios) reflect the fact that Krum selects an individual client model, and clients do not update across rounds.
- FedProx values (0.7721 down to 0.2953) reflect the broken SGD loop.

### Table V (`tab:deployment_guidance`)
- Practitioner guidance table derived from the benchmark. Recommendation of Median is supported by empirical attack results, but recommendations for FedProx and FedAvg should reflect the single-round implementation nature.

---

## 11. Figure Consistency Audit

1. **Figure 1 (`figures/figure1_main_results.pdf`):** Matches Table I values.
2. **Figure 2 (`figures/figure2_scalability.pdf`):** Left panel plots AUROC across 7, 14, 21, and 28 clients based on `exp9_scalability_analysis.csv`. As proven in CRIT-05, this experiment was generated by duplicating client dictionary keys.
3. **Figure 3 (`figures/reliability_curves.pdf` & `precision_recall_curves.pdf`):** Curves match `ablation_and_calibration_metrics.csv`.
4. **Figure 4 (`figures/figure4_feature_drift.pdf`):** CV values match `exp5_feature_importance_aggregated.csv` (Bicarbonate 1.46, BUN 1.04). However, features 24, 27, 28, 29, and 30 show 0.0 importance because they were hardcoded dummy zero columns in SQL.
5. **Figure 5 (`figures/figure5_privacy_tradeoff.pdf`):** Relies on `exp7_differential_privacy.csv`. Displays box plots across 5 seeds where baseline entries have identical values (0 variance).

---

## 12. Mathematical Audit

1. **Equation (1) (FL ERM):** Mathematically correct standard formulation.
2. **Algorithm 1:** Inconsistent with implementation. Implementation does not compute $\Delta \mathbf{w}_k^t$, does not warm-start $\mathbf{w}_k \leftarrow \mathbf{w}^t$, and does not run local SGD for FedAvg.
3. **Equations (2)–(4) (FedF2 & $F_2$ score):**
   - $F_2 = \frac{5 \cdot P \cdot R}{4 \cdot P + R}$ is mathematically correct for $\beta=2$.
   - The derivation that an always-positive classifier has $F_2 = \frac{5p}{4p+1} \approx 0.38$ at prevalence $p=0.11$ is algebraically correct.
4. **Equation (5) (Coordinate-wise Median):** Mathematically correct.
5. **Krum Formulation (Section III-E & Algorithm 2):**
   - Text defines $s_i = \sum_{j \in \mathcal{N}_i} \|\Delta \mathbf{w}_i - \Delta \mathbf{w}_j\|_2^2$ with $m = K - \lfloor\sqrt{K}\rfloor - 1 = 4$.
   - In `src/training/federated.py`, distance is unsquared: `np.linalg.norm(coefs[i] - coefs[j])`, includes self-distance 0, and sums over $f = \text{int}(7/2) - 1 = 2$ neighbors.
6. **Equation (6) (ECE):** Standard Expected Calibration Error formulation. Correct.

---

## 13. Citation Audit

Cross-checking all 43 citations in `main.tex` against `references.bib` and cited literature revealed three significant contextual misattributions:
1. **Ransomware Citation Misattribution (`main.tex` L98):**
   - *Text:* *"Ransomware attacks on hospital IT systems further increase the risk of centralized storage~\cite{mothukuri2021survey}."*
   - *Cited Source:* Mothukuri et al., *"A Survey on Security and Privacy of Federated Learning"*, FGCS 2021.
   - *Issue:* Mothukuri et al. is a technical survey on federated learning threats (poisoning, backdoor, DP, SMPC). It is not an empirical report or study on hospital IT ransomware attacks.
2. **Hospital Deployment Misattribution (`main.tex` L144):**
   - *Text:* *"End-to-end evaluation on a real multi-hospital deployment is future work~\cite{nishio2019client}."*
   - *Cited Source:* Nishio & Yonetani, *"Client Selection for Federated Learning with Heterogeneous Resources in Mobile Edge"*, IEEE ICC 2019.
   - *Issue:* Nishio & Yonetani focuses on cellular and mobile edge device scheduling over wireless links. It has nothing to do with multi-hospital hospital networks or clinical EHR deployments.
3. **Healthcare Skew Misattribution (`main.tex` L102):**
   - *Text:* *"in healthcare, where class ratios vary from site to site, this problem is especially acute~\cite{li2020federated}."*
   - *Cited Source:* Qinbin Li et al., *"Federated learning on non-iid data silos: An experimental study"*, ICDE 2022.
   - *Issue:* Qinbin Li et al. evaluates synthetic Dirichlet splits on computer vision and NLP benchmarks (CIFAR-10, ImageNet, Sentiment140). It does not analyze clinical EHR data or hospital class ratios.

---

## 14. References.bib Integrity Audit

1. **Uncited BibTeX Entries (12 references):**
   The following 12 entries exist in `paper/references.bib` but are never cited in `paper/main.tex`:
   - `bell2020secure` (ACM CCS 2020)
   - `bonawitz2019towards` (SysML 2019)
   - `chen2019draco` (ICML 2018)
   - `damaskinos2020byzantine` (arXiv 2020)
   - `hsieh2020non` (ICML 2020)
   - `knaus1985apache` (Crit Care Med 1985)
   - `mhamdi2018bulyan` (ICML 2018)
   - `politou2019handling` (IJMI 2019)
   - `pristrom2020hipaa` (HHS 2013)
   - `rajkomar2018scalable` (NPJ Digit Med 2018)
   - `shickel2017deep` (IEEE JBHI 2017)
   - `yang2020federated` (AISTATS 2022)
2. **Metadata and Key Mismatches:**
   - `yang2020federated`: Authors are *John Nguyen, Kshitiz Malik, Hongyuan Zhan, et al.* (AISTATS 2022). The key name (`yang2020...`) does not match any author or publication year.
   - `pristrom2020hipaa`: Author is *U.S. Department of Health and Human Services (2013)*. The key references `pristrom2020`.
   - `li2020federated`: Key indicates 2020, but the cited paper was published in *IEEE ICDE 2022*.
   - `sheller2020brain`: Key indicates 2020, but booktitle indicates *BrainLes 2018 (published 2019)*.
3. **Syntax & DOIs:** BibTeX syntax is clean with no unescaped characters or unclosed braces. Valid DOIs are provided for modern journal entries (e.g., `biswas2025flpnexainet`, `eicu2018`, `zhao2025privacy`, `johnson2023mimic`).

---

## 15. Unsupported Claims

1. **Claim of Multi-Round Convergence:**
   - *Claim:* *"In our runs, validation performance plateaued after about five rounds (curves not shown)."* (`main.tex` L265).
   - *Fact:* In the codebase, FedAvg, FedF2, and Median train from scratch with L-BFGS independently every round. The validation performance is identical from Round 1 through Round 20. It did not "plateau"; it was static.
2. **Claim of Validated Severity Scores:**
   - *Claim:* Model training incorporates SOFA score, SAPS II score, and Charlson comorbidity index (`main.tex` L139).
   - *Fact:* All three variables are hardcoded constant zeros in both MIMIC-IV and eICU datasets.
3. **Claim of Differential Privacy Guarantee:**
   - *Claim:* Model update satisfies $(\epsilon=4.36, \delta=10^{-5})$-DP tracked per client via moments accountant (`main.tex` L83, L244).
   - *Fact:* The code runs a basic single-shot Gaussian mechanism with no moments accountant. The value 4.36 was introduced as a manual string edit.
4. **Claim of Scalability to 28 Client Sites:**
   - *Claim:* AUROC remains stable as client count increases from 7 to 28 (`main.tex` L42, Fig. 2).
   - *Fact:* The 28 clients were created by repeating the 7 care units 4 times.

---

## 16. Potentially Suspicious / Unverifiable Results

1. **Figure 5 DP-SGD Boxplots (`results/plots/exp7_differential_privacy.csv`):**
   - The CSV file underlying Figure 5 contains identical values for all 5 baseline seeds:
     - Seed 42: AUROC 0.8784, Brier 0.0617, ECE 0.0088, Recall 0.435, Precision 0.698
     - Seed 44: AUROC 0.8784, Brier 0.0617, ECE 0.0088, Recall 0.435, Precision 0.698
     - Seed 45: AUROC 0.8784, Brier 0.0617, ECE 0.0088, Recall 0.435, Precision 0.698
     - Seed 46: AUROC 0.8784, Brier 0.0617, ECE 0.0088, Recall 0.435, Precision 0.698
     - Seed 47: AUROC 0.8784, Brier 0.0617, ECE 0.0088, Recall 0.435, Precision 0.698
   - Repeated identical floats across independent random seeds strongly suggest manual placeholder construction.
2. **Identical Metric Repetitions in Summary Tables:**
   - In `results/summary/table1_main_results.csv`, Centralized LR, FedAvg, and Byzantine Attack (1/7) all have the exact same Brier Score (`0.0617`) and ECE (`0.0088`).
3. **Repeated AUROC in Table III Summary:**
   - In `results/summary/table3_aggregation.csv`, FedProx with $\mu=0.001$, $\mu=0.01$, and $\mu=0.1$ all report AUROC `0.8591193492849806`.

---

## 17. Internal Contradictions

1. **Abstract vs Table I Calibration Threshold:**
   - Abstract L83 and Table I L280 claim uncalibrated FedAvg at $\tau=0.05$ achieves 86.3% recall and 23.9% precision.
   - Code evaluation demonstrates that uncalibrated FedAvg at $\tau=0.05$ achieves 99.91% recall and 11.45% precision.
2. **Single Run vs Multi-Run Discrepancy:**
   - Section III-A (L135) and Section IV-D (L42) state: *"Only FedAvg was repeated; all other results, including Tables II and IV, are single runs with seed 42"* and *"this is a single run at a single privacy budget"*.
   - Figure 5 caption (L61) contradicts this: *"Box plots compare AUROC (left), Brier score (center), and ECE (right) for the non-private federated baseline and the DP-SGD model across multiple seeded runs."*
3. **Feature Count Discrepancy:**
   - Manuscript states 31 features (L83, L139, L150, L153, L342).
   - Project configuration and cached data define and contain 32 features.
4. **Total Cohort vs Training Samples in eICU:**
   - Manuscript L68 claims "22,361 training samples across 7 clients".
   - 22,361 is the total cohort; training samples are 15,652.
5. **MIMIC-IV Age Standard Deviation:**
   - Manuscript L68 reports MIMIC-IV age as $64.5 \pm 15.8$ years.
   - Empirical calculation on `data/cache/mimic_iv_cohort.csv` yields Mean 64.5, SD 17.1 years.
6. **Unresolved Author TODO Comments in LaTeX:**
   The LaTeX file contains 5 explicit `% TODO(authors)` comments acknowledging unresolved scientific contradictions:
   - Line 133: Library versions for XGBoost and DP accountant.
   - Line 140: Outcome definition, unit of analysis, imputation, patient-level splitting, and scaler fitting.
   - Line 245: DP-SGD step count and accountant discrepancy ($\epsilon=1.3$ vs $\epsilon=4.36$).
   - Line 433: Missing $\mu$ sweep table.
   - Line 468: Missing description of data partitioning for 28 clients and dropout.

---

## 18. IEEE Submission Risks

### CRITICAL RISKS (Immediate Desk Rejection / Scientific Misconduct Flag)
1. **Hardcoded Zero Clinical Features:** Claiming SOFA, SAPS II, Charlson index, platelets, and INR as active model predictors while they are 100% constant zeros in the dataset is a severe breach of research integrity.
2. **Fabricated DP Accounting Claim:** Asserting an $(\epsilon=4.36, \delta=10^{-5})$ guarantee verified by moments accountant when the code contains no accountant and was renamed from $\epsilon=1.0$ in git commits.
3. **Pseudo-Federated Iteration Loop:** Reporting 5-round and 20-round convergence when local models are trained independently with L-BFGS from scratch without weight transfer.
4. **Synthetic Scalability via Duplication:** Simulating 28 clients by quadrupling dictionary keys of 7 clients and claiming linear scalability without degradation.

### HIGH RISKS (Major Reviewer Rejection Points)
5. **Implementation Flaw in FedProx:** Attributing FedProx failure to clinical Non-IID data when it was caused by dead code (`max(0, epochs-1) = 0`) and uninitialized 1-epoch SGD.
6. **Unrunnable Codebase:** `exp1_baseline_multimodel.py` crashes on execution due to the 31 vs 32 feature mismatch.
7. **Global Feature Leakage:** Fitting `StandardScaler` on pooled client data on the server before federated rounds violates the premise of federated learning.
8. **Silent Patient Exclusions:** Excluding 3,948 patients (8.6% of training data) from federated clients without documenting it in the cohort construction.

### MEDIUM RISKS (Substantial Revisions Required)
9. **Citation Topic Mismatches:** Citing mobile edge client selection (Nishio 2019) for hospital networks, and FL surveys (Mothukuri 2021) for ransomware attacks.
10. **Mathematical Mismatches:** Krum formula in text uses squared distance and $m=4$, while code uses unsquared distance and $m=2$.
11. **12 Uncited References in `.bib`:** Incomplete cleanup of bibliographic entries.

---

## 19. Claims That Are Stronger Than the Evidence

1. *"Privacy loss accumulates over all local steps and rounds and is tracked per client with a moments accountant [10]... the accumulated budget is $\epsilon=4.36$."*  
   **Reality:** No moments accountant exists in the project; noise scale was computed with a one-shot formula, and $\epsilon=4.36$ was manually typed into text and tables.
2. *"AUROC stays above 0.88 as the number of clients increases from 7 to 28..."*  
   **Reality:** The 28 clients were created by repeating the same 7 care units 4 times.
3. *"In our runs, validation performance plateaued after about five rounds..."*  
   **Reality:** Rounds 1 through 20 are mathematically identical because clients fit from scratch each round.
4. *"FedProx’s AUROC is below FedAvg’s in every configuration we ran... this gap and its instability suggest sensitivity to implementation or hyperparameters that we did not isolate."*  
   **Reality:** The proximal regularization loop never ran because `epochs=1` caused the loop range `max(0, epochs - 1)` to be 0.
5. *"characterised by 31 variables: ... severity scores (SOFA, SAPS II, Charlson index)."*  
   **Reality:** SOFA, SAPS II, and Charlson index are all hardcoded constant zeros in the data.

---

## 20. Reproducibility Assessment

- **Software Stack:** Manuscript claims Python 3.14, NumPy 2.2, Pandas 2.2, and Scikit-Learn 1.6. The virtual environment actually contains Python 3.14.4, NumPy 2.4.6, Pandas 2.3.3, and Scikit-Learn 1.8.0.
- **Hardware & Runtime:** Claims 42 seconds for 5 rounds of FedAvg on Intel Xeon E-2286M with 32 GB RAM. This runtime is realistic.
- **Independent Execution Status:**
  - `experiments/apply_platt_scaling.py`: Reproducible (produces AUROC 0.8784).
  - `experiments/exp_xgboost_federated.py`: Reproducible (produces AUROC 0.9243 centralized, 0.9155 federated ensemble).
  - `experiments/exp_robustness_fedf2.py`: Reproducible (matches Table IV numbers).
  - `experiments/exp1_baseline_multimodel.py`: **FAILS WITH CRITICAL EXCEPTION** (`ValueError: Expected 31 features, got 32`).

---

## 21. Final Verdict

### **RED — Major validity problems detected**

**Submission Decision:** **DO NOT SUBMIT TO IEEE J-BHI IN CURRENT STATE.**

**Mandatory Pre-Submission Remediation Checklist:**
1. **Re-extract Clinical Features:** Correct `src/data/loader.py` to extract genuine SOFA scores, SAPS II scores, Charlson indices, platelet counts, and INR values from PhysioNet BigQuery tables, or remove all textual mentions and citations of these scores from the paper.
2. **Implement Real Federated Local SGD:** Rewrite `_train_fedavg_client` to accept `global_weights`, initialize client models from global weights each round, and train via iterative local SGD mini-batches so that multi-round optimization genuinely takes place.
3. **Fix FedProx Implementation:** Fix the proximal loop in `_train_fedprox_client` so that proximal regularization $\frac{\mu}{2}\|\mathbf{w} - \mathbf{w}^t\|^2$ is actually evaluated and applied during local SGD steps.
4. **Implement Formal DP Accounting:** Integrate a verified differential privacy accountant (e.g., `opacus.accountants.RDPAccountant` or `prv_accountant`) to compute the exact $(\epsilon, \delta)$ privacy budget accumulated across the actual training steps, or remove claims of moments accountant verification.
5. **Remove or Properly Redesign Scalability:** Either perform genuine hospital-level sub-partitioning (e.g., using all 208 hospitals in eICU-CRD) or completely remove the 28-client scalability claims and Figure 2.
6. **Correct Calibration Mislabels:** Meticulously update Table I and Section IV-A to reflect that $\tau=0.05$ is an operating point of the Platt-calibrated model, not the raw model.
7. **Harmonize Feature Counts:** Update the manuscript to reflect 32 features, update MLP architecture to $32 \to 64 \to 32 \to 1$ (4,225 parameters), and fix `MLPModel` input dimensions.
8. **Clean Citations and TODOs:** Remove all 5 internal `% TODO(authors)` comments from `main.tex`, remove 12 uncited BibTeX entries, and correct mismatched citations (`mothukuri2021survey`, `nishio2019client`, `li2020federated`).
