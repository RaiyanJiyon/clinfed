#!/usr/bin/env python
"""External validation diagnostic audits (MICIC-IV -> 207 unseen eICU-CRD hospitals).

Produces:
- results/clean_rebuild/external_val_c_sweep.csv
- results/clean_rebuild/external_val_single_units.csv
- results/clean_rebuild/external_val_early_stopping.csv
- results/clean_rebuild/external_val_leave_two_out.csv
- results/clean_rebuild/external_val_hospital_bootstrap.csv (incl. C=0.01 sensitivity)
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.exp_clean_rebuild import (
    hospital_bootstrap_ci,
    make_trainer,
    train_centralized_sgd,
)
from src.data.impute import impute_pair
from src.data.loader import load_dataset_with_df
from src.data.split import distribute_by_care_unit, client_rows
from src.training.federated import sigmoid

logging.basicConfig(level=logging.WARNING)

SEEDS = [42, 123, 456, 789, 1000]
OUT_DIR = Path("results/clean_rebuild")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    df, _, y = load_dataset_with_df(use_cache=True)
    e_df = pd.read_csv("data/cache/eicu_cohort_processed.csv")
    n_deaths = int(e_df["hospital_expire_flag"].sum())
    n_total = len(e_df)
    print(f"eICU mortality: {n_deaths:,} / {n_total:,} = {n_deaths / n_total * 100:.4f}%")

    meta = {
        "subject_id", "hadm_id", "stay_id", "first_careunit", "hospital_expire_flag",
        "patientunitstayid", "patient_id", "hospitalid", "unittype",
    }
    shared_26 = sorted(
        c for c in (set(df.columns) & set(e_df.columns)) - meta
        if df[c].std() > 0 and e_df[c].std() > 0
    )

    Xm_raw = df[shared_26].fillna(0.0).values
    Xe_raw = e_df[shared_26].fillna(0.0).values
    ye = e_df["hospital_expire_flag"].values.astype(int)
    hosp_ids = e_df["hospitalid"].values

    # 1. Centralized LR regularization sweep (C in 1e-4 .. 100)
    print("\n[1/4] Centralized LR C-sweep (5 seeds, shared features incl. gender_M)...")
    c_rows = []
    for C in [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]:
        mv, ea = [], []
        for s in SEEDS:
            tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, random_state=s, stratify=y)
            tr = client_rows(df, tr)
            Xm, Xe = impute_pair(Xm_raw, Xe_raw, tr, shared_26)
            va, _ = train_test_split(tmp, test_size=0.50, random_state=s, stratify=y[tmp])
            sc = StandardScaler().fit(Xm[tr])
            clf = LogisticRegression(C=C, max_iter=2000, random_state=s, class_weight="balanced").fit(
                sc.transform(Xm[tr]), y[tr]
            )
            mv.append(roc_auc_score(y[va], clf.predict_proba(sc.transform(Xm[va]))[:, 1]))
            ea.append(roc_auc_score(ye, clf.predict_proba(sc.transform(Xe))[:, 1]))
        c_rows.append({
            "C": C,
            "mimic_val_mean": float(np.mean(mv)),
            "mimic_val_std": float(np.std(mv, ddof=1)),
            "eicu_mean": float(np.mean(ea)),
            "eicu_std": float(np.std(ea, ddof=1)),
        })
        print(f"  C={C:<7} | MIMIC val={np.mean(mv):.4f}±{np.std(mv, ddof=1):.4f} | eICU={np.mean(ea):.4f}±{np.std(ea, ddof=1):.4f}")
    pd.DataFrame(c_rows).to_csv(OUT_DIR / "external_val_c_sweep.csv", index=False)

    # 2. Single-unit ICU models evaluated zero-shot on eICU-CRD
    print("\n[2/4] Single-unit ICU models -> eICU-CRD zero-shot (5 seeds)...")
    unit_scores: dict[str, list[tuple[int, float, float]]] = {}
    for s in SEEDS:
        tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, random_state=s, stratify=y)
        tr = client_rows(df, tr)
        Xm, Xe = impute_pair(Xm_raw, Xe_raw, tr, shared_26)
        clean = distribute_by_care_unit(Xm[tr], y[tr], df.iloc[tr]["first_careunit"], min_patients_per_unit=100)
        sc = StandardScaler().fit(Xm[tr])
        for unit, (Xc, yc) in sorted(clean.items()):
            clf = LogisticRegression(C=1.0, max_iter=2000, random_state=s, class_weight="balanced").fit(
                sc.transform(Xc), yc
            )
            auc_e = float(roc_auc_score(ye, clf.predict_proba(sc.transform(Xe))[:, 1]))
            auc_m = float(roc_auc_score(y[tmp], clf.predict_proba(sc.transform(Xm[tmp]))[:, 1]))
            unit_scores.setdefault(unit, []).append((len(yc), auc_m, auc_e))

    u_rows = []
    for unit, vals in sorted(unit_scores.items(), key=lambda kv: -np.mean([v[2] for v in kv[1]])):
        ns = float(np.mean([v[0] for v in vals]))
        am = [v[1] for v in vals]
        ae = [v[2] for v in vals]
        u_rows.append({
            "unit": unit,
            "mean_n_train": ns,
            "mimic_auroc_mean": float(np.mean(am)),
            "eicu_auroc_mean": float(np.mean(ae)),
            "eicu_auroc_std": float(np.std(ae, ddof=1)),
        })
        print(f"  {unit:48s} | n≈{ns:6.0f} | MIMIC={np.mean(am):.4f} | eICU={np.mean(ae):.4f}±{np.std(ae, ddof=1):.4f}")
    pd.DataFrame(u_rows).to_csv(OUT_DIR / "external_val_single_units.csv", index=False)

    # 3. Early-stopping SGD (1, 2, 5, 10 epochs)
    print("\n[3/4] Centralized SGD early stopping -> eICU-CRD (5 seeds)...")
    es_rows = []
    for ep in [1, 2, 5, 10]:
        ea = []
        for s in SEEDS:
            tr, _ = train_test_split(np.arange(len(y)), test_size=0.30, random_state=s, stratify=y)
            tr = client_rows(df, tr)
            Xm, Xe = impute_pair(Xm_raw, Xe_raw, tr, shared_26)
            w, sc = train_centralized_sgd(Xm[tr], y[tr], epochs=ep, batch_size=64, lr=0.05, l2_reg=1e-4, seed=s)
            auc_e = float(roc_auc_score(ye, sigmoid(sc.transform(Xe) @ w["coef"] + w["intercept"])))
            ea.append(auc_e)
            es_rows.append({"seed": s, "epochs": ep, "eicu_auroc": auc_e})
        print(f"  Cent SGD epochs={ep:2d} | eICU={np.mean(ea):.4f}±{np.std(ea, ddof=1):.4f}")
    pd.DataFrame(es_rows).to_csv(OUT_DIR / "external_val_early_stopping.csv", index=False)

    # 4. Post hoc leave-two-out test + hospital bootstrap incl. C=0.01
    print("\n[4/4] Post hoc leave-two-out test & hospital bootstrap (incl. C=0.01 sensitivity)...")
    drop_units = {row["unit"] for row in u_rows[-2:]}  # u_rows is sorted best to worst on eICU
    print(f"  Dropping (post hoc): {sorted(drop_units)}")
    lo_res: dict[str, list[float]] = {
        "Cent LR (all 7)": [],
        "Cent LR (without 2 worst)": [],
        "FedAvg (all 7)": [],
        "FedAvg (without 2 worst)": [],
        "Median (all 7)": [],
    }
    scores = {
        "Cent (C=1.0)": np.zeros(len(ye)),
        "Cent (C=0.01)": np.zeros(len(ye)),
        "Cent (10-ep SGD)": np.zeros(len(ye)),
        "FedAvg": np.zeros(len(ye)),
        "Krum": np.zeros(len(ye)),
        "Median": np.zeros(len(ye)),
    }

    for s in SEEDS:
        tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, random_state=s, stratify=y)
        tr = client_rows(df, tr)
        Xm, Xe = impute_pair(Xm_raw, Xe_raw, tr, shared_26)
        va, te = train_test_split(tmp, test_size=0.50, random_state=s, stratify=y[tmp])
        clean = distribute_by_care_unit(Xm[tr], y[tr], df.iloc[tr]["first_careunit"], min_patients_per_unit=100)
        clean_no = {k: v for k, v in clean.items() if k not in drop_units}

        sc_all = StandardScaler().fit(Xm[tr])
        clf1 = LogisticRegression(C=1.0, max_iter=2000, random_state=s, class_weight="balanced").fit(sc_all.transform(Xm[tr]), y[tr])
        p1 = clf1.predict_proba(sc_all.transform(Xe))[:, 1]
        scores["Cent (C=1.0)"] += p1 / len(SEEDS)
        lo_res["Cent LR (all 7)"].append(float(roc_auc_score(ye, p1)))

        clf01 = LogisticRegression(C=0.01, max_iter=2000, random_state=s, class_weight="balanced").fit(sc_all.transform(Xm[tr]), y[tr])
        scores["Cent (C=0.01)"] += clf01.predict_proba(sc_all.transform(Xe))[:, 1] / len(SEEDS)

        wsg, scsg = train_centralized_sgd(Xm[tr], y[tr], epochs=10, batch_size=64, lr=0.05, l2_reg=1e-4, seed=s)
        scores["Cent (10-ep SGD)"] += sigmoid(scsg.transform(Xe) @ wsg["coef"] + wsg["intercept"]) / len(SEEDS)

        X_no = np.vstack([v[0] for v in clean_no.values()])
        y_no = np.concatenate([v[1] for v in clean_no.values()])
        sc_no = StandardScaler().fit(X_no)
        clf_no = LogisticRegression(C=1.0, max_iter=2000, random_state=s, class_weight="balanced").fit(sc_no.transform(X_no), y_no)
        lo_res["Cent LR (without 2 worst)"].append(float(roc_auc_score(ye, clf_no.predict_proba(sc_no.transform(Xe))[:, 1])))

        for name, strat in [("FedAvg", "fedavg"), ("Median", "median"), ("Krum", "krum")]:
            trnr = make_trainer(clean, (Xm[va], y[va]), (Xm[te], y[te]), strategy=strat, seed=s)
            out = trnr.train()
            pe = trnr.predict_proba(out["final_weights"], Xe)
            scores[name] += pe / len(SEEDS)
            if name == "FedAvg":
                lo_res["FedAvg (all 7)"].append(float(roc_auc_score(ye, pe)))
            elif name == "Median":
                lo_res["Median (all 7)"].append(float(roc_auc_score(ye, pe)))

        trnr_no = make_trainer(clean_no, (Xm[va], y[va]), (Xm[te], y[te]), strategy="fedavg", seed=s)
        out_no = trnr_no.train()
        lo_res["FedAvg (without 2 worst)"].append(float(roc_auc_score(ye, trnr_no.predict_proba(out_no["final_weights"], Xe))))

    lo_rows = []
    print("\nLeave-two-out results (5 seeds):")
    for k, v in lo_res.items():
        print(f"  {k:22s}: {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")
        lo_rows.append({"model": k, "eicu_auroc_mean": float(np.mean(v)), "eicu_auroc_std": float(np.std(v, ddof=1))})
    pd.DataFrame(lo_rows).to_csv(OUT_DIR / "external_val_leave_two_out.csv", index=False)

    ci_stats, pvals = hospital_bootstrap_ci(ye, scores, hosp_ids, n_boot=1000, seed=42)
    boot_rows = [
        {"model": k, "mean_auroc": v[0], "ci_lo": v[1], "ci_hi": v[2], "p_vs_median": pvals.get(k, np.nan)}
        for k, v in ci_stats.items()
    ]
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_DIR / "external_val_hospital_bootstrap.csv", index=False)
    print("\nHospital-cluster bootstrap (1,000 resamples over 207 hospitals):")
    print(boot_df.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
