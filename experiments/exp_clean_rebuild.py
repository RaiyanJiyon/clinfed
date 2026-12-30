#!/usr/bin/env python
"""Clean Rebuild Experiment Suite — 100% reproducible, true multi-round FL.

Every table, number, and figure in paper/main.tex is produced strictly by this script
and saved under results/clean_rebuild/.

Key guarantees:
- True multi-round SGD (T=10 rounds, E=1 epoch, B=64, lr=0.05, l2=1e-4, class_weight='balanced').
- Exact same optimizer, schedule, and class weighting for BOTH non-private and DP-SGD.
- BOTH centralized and federated models are Platt-calibrated on validation data before
  any threshold comparison.
- Worst-case client (Neuro SICU, n=931) RDP privacy budget reported alongside sigma.
- Explicit 25 non-constant shared features for MIMIC-IV -> eICU-CRD external validation
  (excluding gender_M [absent in eICU] and insurance_medicare [constant 1.0 in eICU]).
- Asserts max|w_T - w_1| > 0 to prove genuine multi-round training.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.special import comb, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset_with_df
from src.data.split import distribute_by_care_unit
from src.evaluation.metrics import calculate_expected_calibration_error, compute_calibration_curve
from src.training.federated import FederatedTrainer, sigmoid

logging.basicConfig(level=logging.WARNING)

SEEDS = [42, 123, 456, 789, 1000]
DP_SEEDS = [42, 123, 456]
ROUNDS = 10
EPOCHS = 1
BATCH = 64
LR = 0.05
L2 = 1e-4
DELTA = 1e-5
CLIP = 1.0

OUT_DIR = Path("results/clean_rebuild")
FIG_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def rdp_eps(n_samples: int, batch_size: int, sigma: float, rounds: int, epochs: int, delta: float = DELTA) -> float:
    """Poisson-subsampled Gaussian RDP accounting upper bound (approximation for shuffled epochs)."""
    if sigma <= 0:
        return float("inf")
    q = min(1.0, batch_size / max(1, n_samples))
    steps = rounds * epochs * int(np.ceil(n_samples / batch_size))
    best = float("inf")
    for alpha in range(2, 65):
        terms = []
        for j in range(alpha + 1):
            t = np.log(comb(alpha, j, exact=False))
            if j > 0:
                t += j * np.log(q)
            if alpha - j > 0:
                t += (alpha - j) * np.log(1.0 - q)
            t += (j * (j - 1)) / (2.0 * sigma * sigma)
            terms.append(t)
        eps = steps * (logsumexp(terms) / (alpha - 1)) + np.log(1.0 / delta) / (alpha - 1)
        if eps < best:
            best = eps
    return float(best)


def platt_calibrate_from_logits(logits_val: np.ndarray, y_val: np.ndarray, logits_eval: np.ndarray) -> np.ndarray:
    lr = LogisticRegression(max_iter=1000, random_state=0)
    lr.fit(np.clip(logits_val, -30.0, 30.0).reshape(-1, 1), y_val)
    return lr.predict_proba(np.clip(logits_eval, -30.0, 30.0).reshape(-1, 1))[:, 1]


def threshold_for_recall(y_val: np.ndarray, p_val: np.ndarray, target: float = 0.85) -> float:
    best_t, best_gap = 0.5, 1e9
    for t in np.linspace(0.01, 0.99, 197):
        rec = recall_score(y_val, (p_val >= t).astype(int), zero_division=0)
        gap = abs(rec - target)
        if gap < best_gap:
            best_gap, best_t = gap, float(t)
    return best_t


def make_trainer(clients, va, te, strategy="fedavg", seed=42, **kw) -> FederatedTrainer:
    return FederatedTrainer(
        clients=clients,
        val_data=va,
        test_data=te,
        num_rounds=ROUNDS,
        local_epochs=EPOCHS,
        batch_size=BATCH,
        learning_rate=LR,
        l2_reg=L2,
        class_weight="balanced",
        aggregation_strategy=strategy,
        random_seed=seed,
        **kw,
    )


def poison_clients(clean_clients: dict, num_mal: int, attack: str, seed: int) -> dict:
    out = dict(clean_clients)
    names = sorted(out.keys())
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(names), min(num_mal, len(names)), replace=False):
        Xc, yc = out[names[i]]
        yp = yc.copy()
        if attack == "label_flip":
            yp = 1 - yp
        elif attack == "sign_flip":
            yp[rng.choice(len(yp), max(1, int(0.99 * len(yp))), replace=False)] = 1
        elif attack == "adaptive":
            yp = 1 - yp
            yp[rng.choice(len(yp), max(1, int(0.50 * len(yp))), replace=False)] = 1
        if len(np.unique(yp)) < 2:
            yp[0] = 1 - yp[0]
        out[names[i]] = (Xc, yp)
    return out


def split_mimic(df, X, y, seed):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y)
    va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y[tmp])
    clean = distribute_by_care_unit(X[tr], y[tr], df.iloc[tr]["first_careunit"], min_patients_per_unit=100)
    return (X[tr], y[tr]), (X[va], y[va]), (X[te], y[te]), clean


def eval_platt_and_metrics(w, scaler, X_va, y_va, X_te, y_te):
    lv = scaler.transform(X_va) @ w["coef"] + float(w["intercept"])
    lt = scaler.transform(X_te) @ w["coef"] + float(w["intercept"])
    p_va = platt_calibrate_from_logits(lv, y_va, lv)
    p_te = platt_calibrate_from_logits(lv, y_va, lt)
    tau_85 = threshold_for_recall(y_va, p_va, 0.85)
    return {
        "auroc": float(roc_auc_score(y_te, p_te)),
        "auprc": float(average_precision_score(y_te, p_te)),
        "brier": float(brier_score_loss(y_te, p_te)),
        "ece": float(calculate_expected_calibration_error(y_te, p_te)),
        "recall_39": float(recall_score(y_te, (p_te >= 0.39).astype(int), zero_division=0)),
        "prec_39": float(precision_score(y_te, (p_te >= 0.39).astype(int), zero_division=0)),
        "tau_85": tau_85,
        "recall_85": float(recall_score(y_te, (p_te >= tau_85).astype(int), zero_division=0)),
        "prec_85": float(precision_score(y_te, (p_te >= tau_85).astype(int), zero_division=0)),
        "p_te": p_te,
        "p_raw_te": sigmoid(lt),
    }


def main():
    t_start = time.time()
    df, X, y = load_dataset_with_df(use_cache=True)

    # ── 1. Unified 5-seed Benchmark + Convergence Curves ──────────────────────
    print("[1/5] Running unified 5-seed benchmark (true multi-round SGD)...")
    t1_rows, conv_rows = [], []
    seed42_cal_data = {}

    for s in SEEDS:
        (X_tr, y_tr), (X_va, y_va), (X_te, y_te), clean = split_mimic(df, X, y, s)
        sc = StandardScaler().fit(X_tr)

        # Centralized LR (Platt-calibrated identically!)
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=s, class_weight="balanced")
        clf.fit(sc.transform(X_tr), y_tr)
        wc = {"coef": clf.coef_[0], "intercept": float(clf.intercept_[0])}
        mc = eval_platt_and_metrics(wc, sc, X_va, y_va, X_te, y_te)
        mc_row = {k: v for k, v in mc.items() if k not in ("p_te", "p_raw_te")}
        mc_row.update({"seed": s, "config": "Centralized LR (Platt)"})
        t1_rows.append(mc_row)
        if s == 42:
            seed42_cal_data["Centralized LR (Platt)"] = (y_te, mc["p_te"], mc["auprc"], mc["ece"])

        # Local-only per-ICU baselines (using pooled scaler for comparability)
        loc_aucs = []
        for _, (Xc, yc) in clean.items():
            lc = LogisticRegression(C=1.0, max_iter=2000, random_state=s, class_weight="balanced")
            lc.fit(sc.transform(Xc), yc)
            loc_aucs.append(float(roc_auc_score(y_te, lc.predict_proba(sc.transform(X_te))[:, 1])))
        t1_rows.append({"seed": s, "config": "Local-only ICU (mean)", "auroc": float(np.mean(loc_aucs))})
        t1_rows.append({"seed": s, "config": "Local-only ICU (best)", "auroc": float(np.max(loc_aucs))})

        # Federated rules (exact same unified SGD loop)
        specs = [
            ("FedAvg", "fedavg", {}),
            ("FedProx (mu=0.1)", "fedprox", {"fedprox_mu": 0.1}),
            ("FedF2 (g=0.5)", "fedf2", {"fedf2_gamma": 0.5}),
            ("Median", "median", {}),
            ("Krum (m=3)", "krum", {}),
            ("FedAvg + ClipOnly (C=1)", "fedavg", {"clip_norm": CLIP}),
            ("FedAvg + DP (sig=4.8)", "fedavg", {"use_dp": True, "clip_norm": CLIP, "dp_sigma": 4.80}),
        ]
        for label, strat, kw in specs:
            trnr = make_trainer(clean, (X_va, y_va), (X_te, y_te), strategy=strat, seed=s, **kw)
            out = trnr.train()
            # Assert real multi-round update!
            w1 = out["history"][0]["client_results"][0]["weights"]["coef"]
            wR = out["history"][-1]["client_results"][0]["weights"]["coef"]
            assert np.max(np.abs(wR - w1)) > 1e-4, f"{label} did not update!"
            m = eval_platt_and_metrics(out["final_weights"], trnr.scaler, X_va, y_va, X_te, y_te)
            row = {k: v for k, v in m.items() if k not in ("p_te", "p_raw_te")}
            row.update({"seed": s, "config": label})
            t1_rows.append(row)
            for h in out["history"]:
                conv_rows.append({"seed": s, "config": label, "round": h["round"], "val_auroc": h["val_auroc"]})
            if s == 42 and label == "FedAvg":
                seed42_cal_data["FedAvg (Raw)"] = (y_te, m["p_raw_te"], average_precision_score(y_te, m["p_raw_te"]), calculate_expected_calibration_error(y_te, m["p_raw_te"]))
                seed42_cal_data["FedAvg (Platt)"] = (y_te, m["p_te"], m["auprc"], m["ece"])
            if s == 42 and label in ("Median", "FedProx (mu=0.1)"):
                seed42_cal_data[f"{label} (Platt)"] = (y_te, m["p_te"], m["auprc"], m["ece"])

    t1_df = pd.DataFrame(t1_rows)
    conv_df = pd.DataFrame(conv_rows)
    t1_df.to_csv(OUT_DIR / "table1_benchmark_5seed.csv", index=False)
    conv_df.to_csv(OUT_DIR / "convergence_curves.csv", index=False)
    print(t1_df.groupby("config")[["auroc", "auprc", "ece", "recall_39", "prec_39", "recall_85", "prec_85"]].mean().round(4).to_string())

    # ── 2. Table II: Clean vs. Poisoned Degenerate Client (CVICU 19.3%) ───────
    print("\n[2/5] Running Table II calibration ablation (seed 42, CVICU=8,068/41,743=19.3%)...")
    _, (X_va, y_va), (X_te, y_te), clean42 = split_mimic(df, X, y, 42)
    pois42 = dict(clean42)
    cv_name = "Cardiac Vascular Intensive Care Unit (CVICU)"
    Xc, _ = pois42[cv_name]
    yp = np.ones(len(Xc), dtype=int); yp[0] = 0
    pois42[cv_name] = (Xc, yp)

    t2_rows = []
    for scen, cs in [("Clean", clean42), ("Poisoned (CVICU)", pois42)]:
        for label, strat, kw in [("FedAvg", "fedavg", {}), ("FedProx (mu=0.1)", "fedprox", {"fedprox_mu": 0.1}), ("FedF2 (g=0.5)", "fedf2", {"fedf2_gamma": 0.5})]:
            if scen != "Clean" and strat == "fedprox":
                continue
            trnr = make_trainer(cs, (X_va, y_va), (X_te, y_te), strategy=strat, seed=42, **kw)
            out = trnr.train()
            m = eval_platt_and_metrics(out["final_weights"], trnr.scaler, X_va, y_va, X_te, y_te)
            for cal_name, probs, tau in [("No", m["p_raw_te"], 0.50), ("Yes", m["p_te"], 0.39)]:
                if label != "FedAvg" and cal_name == "No":
                    continue
                t2_rows.append({
                    "scenario": scen, "strategy": label, "platt": cal_name,
                    "auroc": m["auroc"], "auprc": m["auprc"],
                    "ece": float(calculate_expected_calibration_error(y_te, probs)),
                    "f2": float(fbeta_score(y_te, (probs >= tau).astype(int), beta=2, zero_division=0)),
                })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(OUT_DIR / "table2_calibration_ablation.csv", index=False)
    print(t2_df.to_string(index=False))

    # ── 3. Table IV: 5-Seed Byzantine Robustness (True Multi-Round) ───────────
    print("\n[3/5] Running Table IV 5-seed Byzantine robustness...")
    strategies = [("FedAvg", "fedavg", {}), ("FedProx", "fedprox", {"fedprox_mu": 0.1}),
                  ("FedF2", "fedf2", {"fedf2_gamma": 0.5}), ("Median", "median", {}), ("Krum", "krum", {})]
    scenarios = [("clean", 0, None), ("label-flip-1", 1, "label_flip"), ("label-flip-2", 2, "label_flip"),
                 ("label-flip-3", 3, "label_flip"), ("sign-flip-1", 1, "sign_flip"), ("sign-flip-2", 2, "sign_flip"),
                 ("adaptive-1", 1, "adaptive"), ("adaptive-2", 2, "adaptive")]
    t4_rows = []
    for s in SEEDS:
        _, (X_va, y_va), (X_te, y_te), clean = split_mimic(df, X, y, s)
        for scen, nm, atk in scenarios:
            cs = clean if atk is None else poison_clients(clean, nm, atk, s)
            for label, strat, kw in strategies:
                trnr = make_trainer(cs, (X_va, y_va), (X_te, y_te), strategy=strat, seed=s, **kw)
                out = trnr.train()
                m = eval_platt_and_metrics(out["final_weights"], trnr.scaler, X_va, y_va, X_te, y_te)
                t4_rows.append({"seed": s, "scenario": scen, "strategy": label, "auroc": m["auroc"],
                                "last_krum_idx": out["history"][-1]["selected_client_idx"]})
    t4_df = pd.DataFrame(t4_rows)
    t4_df.to_csv(OUT_DIR / "table4_byzantine_5seed.csv", index=False)
    pm4 = t4_df.groupby(["scenario", "strategy"])["auroc"].mean().unstack()
    print(pm4.round(4).to_string())

    # ── 4. Tables V & VI: Joint DP+Robust & Worst-Case Client DP Pareto Sweep ─
    print("\n[4/5] Running Joint DP+Robust & DP Pareto sweep (3 seeds, worst-case n=931)...")
    n_min = 931
    t5_rows, t6_rows = [], []
    dp_configs = [
        ("Unclipped", None, 0.0),
        ("Clip-only", CLIP, 0.0),
        ("sig=0.55", CLIP, 0.5544),
        ("sig=0.78", CLIP, 0.7824),
        ("sig=1.26", CLIP, 1.2601),
        ("sig=4.80", CLIP, 4.7985),
    ]
    for label_dp, c_val, sig_val in dp_configs:
        print(f"  {label_dp:10s} -> worst-case eps(n=931)={rdp_eps(n_min, BATCH, sig_val, ROUNDS, EPOCHS):.2f}, mean-n eps(n=5963)={rdp_eps(5963, BATCH, sig_val, ROUNDS, EPOCHS):.2f}")

    for s in DP_SEEDS:
        _, (X_va, y_va), (X_te, y_te), clean = split_mimic(df, X, y, s)
        lf1 = poison_clients(clean, 1, "label_flip", s)
        lf2 = poison_clients(clean, 2, "label_flip", s)
        lf3 = poison_clients(clean, 3, "label_flip", s)

        # Table V: Joint DP (sig=4.80) across clean, LF-1, LF-2, LF-3
        for scen, cs in [("clean", clean), ("label-flip-1", lf1), ("label-flip-2", lf2), ("label-flip-3", lf3)]:
            for label, strat in [("FedAvg", "fedavg"), ("Median", "median"), ("Krum", "krum")]:
                trnr = make_trainer(cs, (X_va, y_va), (X_te, y_te), strategy=strat, seed=s, use_dp=True, clip_norm=CLIP, dp_sigma=4.80)
                out = trnr.train()
                m = eval_platt_and_metrics(out["final_weights"], trnr.scaler, X_va, y_va, X_te, y_te)
                t5_rows.append({"seed": s, "scenario": scen, "strategy": label, "auroc": m["auroc"], "brier": m["brier"], "ece": m["ece"]})

        # Table VI: Pareto sweep across clean and LF-3
        for label_dp, c_val, sig_val in dp_configs:
            eps_worst = rdp_eps(n_min, BATCH, sig_val, ROUNDS, EPOCHS)
            for scen, cs in [("clean", clean), ("label-flip-3", lf3)]:
                for label, strat in [("FedAvg", "fedavg"), ("Median", "median"), ("Krum", "krum")]:
                    kw = {"clip_norm": c_val} if c_val is not None else {}
                    if sig_val > 0:
                        kw.update({"use_dp": True, "dp_sigma": sig_val})
                    trnr = make_trainer(cs, (X_va, y_va), (X_te, y_te), strategy=strat, seed=s, **kw)
                    out = trnr.train()
                    m = eval_platt_and_metrics(out["final_weights"], trnr.scaler, X_va, y_va, X_te, y_te)
                    t6_rows.append({"seed": s, "setting": label_dp, "sigma": sig_val, "eps_worst": eps_worst,
                                    "scenario": scen, "strategy": label, "auroc": m["auroc"]})

    t5_df = pd.DataFrame(t5_rows)
    t6_df = pd.DataFrame(t6_rows)
    t5_df.to_csv(OUT_DIR / "table5_joint_dp_byzantine_3seed.csv", index=False)
    t6_df.to_csv(OUT_DIR / "table6_dp_pareto_3seed.csv", index=False)
    print("\nJoint DP (sig=4.80) summary:\n", t5_df.groupby(["scenario", "strategy"])["auroc"].mean().unstack().round(4).to_string())
    print("\nDP Pareto sweep summary:\n", t6_df.groupby(["scenario", "setting", "strategy"])["auroc"].mean().unstack().round(4).to_string())

    # ── 5. True Zero-Shot External Validation (25 Non-Constant Shared Features) ─
    print("\n[5/5] Running true zero-shot external validation (MIMIC-IV -> 131,517 eICU-CRD, 25 features)...")
    e_df = pd.read_csv("data/cache/eicu_cohort_processed.csv")
    meta = {"subject_id", "hadm_id", "stay_id", "first_careunit", "hospital_expire_flag",
            "patientunitstayid", "patient_id", "hospitalid", "unittype"}
    shared_25 = sorted(c for c in (set(df.columns) & set(e_df.columns)) - meta if df[c].std() > 0 and e_df[c].std() > 0)
    assert len(shared_25) == 25, f"Expected 25 features, got {len(shared_25)}"
    Xm = df[shared_25].fillna(0.0).values
    Xe = e_df[shared_25].fillna(0.0).values
    ye = e_df["hospital_expire_flag"].values.astype(int)

    t7_rows = []
    for s in SEEDS:
        (X_tr, y_tr), (X_va, y_va), (X_te, y_te), clean = split_mimic(df, Xm, y, s)
        sc = StandardScaler().fit(X_tr)
        for name, C in [("Cent (C=1.0)", 1.0), ("Cent (C=0.01)", 0.01)]:
            clf = LogisticRegression(C=C, max_iter=2000, random_state=s, class_weight="balanced").fit(sc.transform(X_tr), y_tr)
            pe = clf.predict_proba(sc.transform(Xe))[:, 1]
            pm = clf.predict_proba(sc.transform(X_te))[:, 1]
            t7_rows.append({"seed": s, "model": name, "mimic_auroc": float(roc_auc_score(y_te, pm)), "eicu_auroc": float(roc_auc_score(ye, pe)), "eicu_auprc": float(average_precision_score(ye, pe))})
        for name, strat in [("FedAvg", "fedavg"), ("Median", "median"), ("Krum", "krum")]:
            trnr = make_trainer(clean, (X_va, y_va), (X_te, y_te), strategy=strat, seed=s)
            out = trnr.train()
            pe = trnr.predict_proba(out["final_weights"], Xe)
            t7_rows.append({"seed": s, "model": name, "mimic_auroc": out["test_auroc"], "eicu_auroc": float(roc_auc_score(ye, pe)), "eicu_auprc": float(average_precision_score(ye, pe))})

    t7_df = pd.DataFrame(t7_rows)
    t7_df.to_csv(OUT_DIR / "table7_external_val_5seed.csv", index=False)
    print(t7_df.groupby("model")[["mimic_auroc", "eicu_auroc", "eicu_auprc"]].agg(["mean", "std"]).round(4).to_string())

    # Paired t-test: Median vs tuned Cent(C=0.01) on eICU
    m_e = t7_df[t7_df.model == "Median"].sort_values("seed")["eicu_auroc"].values
    c_e = t7_df[t7_df.model == "Cent (C=0.01)"].sort_values("seed")["eicu_auroc"].values
    tt, pp = stats.ttest_rel(m_e, c_e)
    print(f"Paired t-test Median vs Cent(C=0.01) on eICU: t={tt:.2f}, p={pp:.4f}")

    # ── Generate ALL Clean Publication Figures ────────────────────────────────
    _generate_figures(t1_df, conv_df, seed42_cal_data, t4_df, t6_df, t7_df)
    print(f"\n✅ CLEAN REBUILD COMPLETE in {time.time() - t_start:.1f}s")


def _generate_figures(t1_df, conv_df, cal_data, t4_df, t6_df, t7_df):
    # 1. Convergence curves (proof of real multi-round FL!)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    palette = {"FedAvg": "#1A365D", "FedProx (mu=0.1)": "#2C7A7B", "FedF2 (g=0.5)": "#D69E2E",
               "Median": "#4A5568", "Krum (m=3)": "#718096", "FedAvg + ClipOnly (C=1)": "#B7791F",
               "FedAvg + DP (sig=4.8)": "#9B2C2C"}
    for cfg in ["FedAvg", "FedProx (mu=0.1)", "FedF2 (g=0.5)", "Median", "Krum (m=3)", "FedAvg + ClipOnly (C=1)", "FedAvg + DP (sig=4.8)"]:
        g = conv_df[conv_df.config == cfg].groupby("round")["val_auroc"]
        ax.plot(g.mean().index, g.mean().values, marker="o", markersize=3.5, linewidth=1.4, label=cfg, color=palette[cfg])
    ax.set_xlabel("Federated Communication Round")
    ax.set_ylabel("Validation AUROC (5-seed mean)")
    ax.set_title("Multi-Round Federated Convergence (T = 10 Rounds)")
    ax.set_xticks(range(1, ROUNDS + 1))
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", ncol=2, fontsize=7.0)
    ax.grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_convergence.pdf", bbox_inches="tight"); plt.close(fig)

    # 2. figure1_main_results.pdf (5-seed AUROC + fair Platt-calibrated Recall at tau=0.39)
    order = ["Centralized LR (Platt)", "FedAvg", "FedProx (mu=0.1)", "FedF2 (g=0.5)", "Median", "Krum (m=3)", "FedAvg + DP (sig=4.8)"]
    lbls = ["Cent. LR", "FedAvg", "FedProx", "FedF2", "Median", "Krum", "DP-SGD\n(σ=4.8)"]
    cols = ["#1A365D", "#2C7A7B", "#319795", "#D69E2E", "#4A5568", "#718096", "#9B2C2C"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    x = np.arange(len(order))
    am = [t1_df[t1_df.config == c].auroc.mean() for c in order]
    as_ = [t1_df[t1_df.config == c].auroc.std(ddof=1) for c in order]
    rm = [t1_df[t1_df.config == c].recall_39.mean() * 100 for c in order]
    rs = [t1_df[t1_df.config == c].recall_39.std(ddof=1) * 100 for c in order]
    axes[0].bar(x, am, yerr=as_, capsize=3, color=cols, edgecolor="#2D3748", linewidth=0.5, width=0.62)
    axes[0].set_ylim(0.82, 0.915); axes[0].set_title("5-Seed Test AUROC (mean ± SD)"); axes[0].set_ylabel("AUROC")
    for i, v in enumerate(am):
        axes[0].text(i, v + as_[i] + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    axes[1].bar(x, rm, yerr=rs, capsize=3, color=cols, edgecolor="#2D3748", linewidth=0.5, width=0.62)
    axes[1].set_ylim(0, 70); axes[1].set_title(r"Recall at $\tau=0.39$ (All Platt-Calibrated)"); axes[1].set_ylabel("Recall (%)")
    for i, v in enumerate(rm):
        axes[1].text(i, v + rs[i] + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(lbls, rotation=16, fontsize=8)
        ax.grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.5); ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "figure1_main_results.pdf", bbox_inches="tight"); plt.close(fig)

    # 3. Reliability & PR curves (fair calibrated comparison)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="#4A5568", linewidth=1.1, label="Perfect Calibration")
    cmap_cal = {"FedAvg (Raw)": "#718096", "FedAvg (Platt)": "#1A365D", "FedProx (mu=0.1) (Platt)": "#2C7A7B",
                "Median (Platt)": "#D69E2E", "Centralized LR (Platt)": "#9B2C2C"}
    for name, (yt, pt, _, ece) in cal_data.items():
        mpv, fop = compute_calibration_curve(yt, pt, n_bins=10)
        ax.plot(mpv, fop, marker="o", markersize=3.8, linewidth=1.2, color=cmap_cal.get(name, "#2D3748"), label=f"{name} (ECE={ece:.3f})")
    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Fraction of Positives"); ax.set_title("Reliability Diagram (True Multi-Round FL)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", fontsize=7.5)
    ax.grid(True, color="#E2E8F0", linestyle="--", linewidth=0.5); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "reliability_curves.pdf", bbox_inches="tight"); plt.close(fig)

    # 4. robustness_comprehensive_comparison.pdf (5-seed heatmap + mean loss)
    scen_order = ["clean", "label-flip-1", "label-flip-2", "label-flip-3", "sign-flip-1", "sign-flip-2", "adaptive-1", "adaptive-2"]
    scen_lbls = ["Clean", "LF-1", "LF-2", "LF-3", "SF-1", "SF-2", "Ad-1", "Ad-2"]
    strat_order = ["FedAvg", "FedProx", "FedF2", "Median", "Krum"]
    pm = t4_df.groupby(["scenario", "strategy"])["auroc"].mean().unstack().loc[scen_order, strat_order]
    ps = t4_df.groupby(["scenario", "strategy"])["auroc"].std(ddof=1).unstack().loc[scen_order, strat_order]
    annot = np.array([[f"{pm.loc[r,c]:.3f}\n±{ps.loc[r,c]:.3f}" for c in strat_order] for r in scen_order])
    mean_loss = ((pm.loc["clean"] - pm.iloc[1:]) / pm.loc["clean"] * 100.0).mean(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.6, 1.0]})
    sns.heatmap(pm.values, annot=annot, fmt="", cmap="YlGnBu", vmin=0.45, vmax=0.90,
                xticklabels=strat_order, yticklabels=scen_lbls, cbar_kws={"label": "Test AUROC"},
                ax=axes[0], linewidths=0.5, linecolor="white", annot_kws={"fontsize": 7.4})
    axes[0].set_title("5-Seed Multi-Round AUROC Under Attack")
    bcols = ["#1A365D", "#2C7A7B", "#D69E2E", "#4A5568", "#718096"]
    bars = axes[1].bar(strat_order, mean_loss.values, color=bcols, edgecolor="#2D3748", linewidth=0.5, width=0.55)
    axes[1].axhline(0, color="#4A5568", linewidth=0.8)
    for b, v in zip(bars, mean_loss.values):
        axes[1].text(b.get_x() + b.get_width() / 2, v + (0.35 if v >= 0 else -0.6), f"{v:.1f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
    axes[1].set_title("Mean Relative AUROC Loss (7 Attacks)"); axes[1].set_ylabel("Mean Loss vs. Clean (%)")
    axes[1].set_ylim(min(-2, mean_loss.min() - 2), mean_loss.max() + 4)
    axes[1].grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.5); axes[1].set_axisbelow(True)
    axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "robustness_comprehensive_comparison.pdf", bbox_inches="tight"); plt.close(fig)

    # 5. figure5_privacy_tradeoff.pdf (Fair calibrated Unclipped vs Clip-only vs DP-SGD)
    sub5 = t1_df[t1_df.config.isin(["FedAvg", "FedAvg + ClipOnly (C=1)", "FedAvg + DP (sig=4.8)"])].copy()
    sub5["label"] = sub5["config"].map({"FedAvg": "FedAvg\n(No Clip)", "FedAvg + ClipOnly (C=1)": "Clip-Only\n(C=1.0)", "FedAvg + DP (sig=4.8)": "DP-SGD\n(σ=4.80)"})
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.2), sharex=True)
    pal5 = {"FedAvg\n(No Clip)": "#1A365D", "Clip-Only\n(C=1.0)": "#D69E2E", "DP-SGD\n(σ=4.80)": "#9B2C2C"}
    for ax, (col, title) in zip(axes, [("auroc", "AUROC (Utility)"), ("brier", "Brier Score (Lower Better)"), ("ece", "ECE (Calibration Error)")]):
        sns.boxplot(data=sub5, x="label", y=col, hue="label", legend=False, palette=pal5, width=0.48, linewidth=0.9, fliersize=0, ax=ax)
        sns.stripplot(data=sub5, x="label", y=col, color="#2D3748", size=4, alpha=0.8, jitter=0.08, ax=ax)
        ax.set_title(title); ax.set_xlabel(""); ax.set_ylabel(col.upper() if col != "brier" else "Brier Score")
        ax.grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.5); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "figure5_privacy_tradeoff.pdf", bbox_inches="tight"); plt.close(fig)

    # 6. figure_dp_pareto.pdf (True unified SGD: Unclipped -> Clip-only -> Noise)
    settings = ["sig=4.80", "sig=1.26", "sig=0.78", "sig=0.55", "Clip-only", "Unclipped"]
    xlbls = []
    for stg in settings:
        if stg == "Clip-only":
            xlbls.append("Clip-only\n(σ=0)")
        elif stg == "Unclipped":
            xlbls.append("Unclipped\n(No DP)")
        else:
            ew = t6_df[t6_df.setting == stg]["eps_worst"].iloc[0]
            sg = t6_df[t6_df.setting == stg]["sigma"].iloc[0]
            xlbls.append(f"σ={sg:.2f}\n(ε={ew:.2f}*)")
    xp = np.arange(len(settings))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    for ax, scen, title in zip(axes, ["clean", "label-flip-3"], ["Clean (0 Malicious Clients)", "Label-Flip Attack (3/7 Malicious)"]):
        for st, col, mk in [("FedAvg", "#1A365D", "o"), ("Median", "#2C7A7B", "s"), ("Krum", "#D69E2E", "^")]:
            ms, ss = [], []
            for stg in settings:
                g = t6_df[(t6_df.scenario == scen) & (t6_df.strategy == st) & (t6_df.setting == stg)]["auroc"]
                ms.append(g.mean()); ss.append(g.std(ddof=1))
            ax.errorbar(xp, ms, yerr=ss, marker=mk, color=col, linewidth=1.6, markersize=5.5, capsize=3, label=st)
        ax.set_xticks(xp); ax.set_xticklabels(xlbls, fontsize=7.6); ax.set_title(title)
        ax.set_xlabel(r"(*Worst-case client $n=931$, $\delta=10^{-5}$, RDP)")
        ax.grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.5); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Test AUROC (mean ± SD, 3 seeds)"); axes[0].legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none")
    fig.tight_layout(); fig.savefig(FIG_DIR / "figure_dp_pareto.pdf", bbox_inches="tight"); plt.close(fig)

    # 7. fig_external_val.pdf (Zero-shot 207-hospital eICU-CRD AUROC)
    ord7 = ["Cent (C=1.0)", "Cent (C=0.01)", "FedAvg", "Median", "Krum"]
    m7 = [t7_df[t7_df.model == c].eicu_auroc.mean() for c in ord7]
    s7 = [t7_df[t7_df.model == c].eicu_auroc.std(ddof=1) for c in ord7]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    bars = ax.bar(ord7, m7, yerr=s7, capsize=3, color=["#718096", "#4A5568", "#2C7A7B", "#1A365D", "#9B2C2C"], edgecolor="#2D3748", linewidth=0.5, width=0.55)
    ax.set_ylim(0.73, 0.845); ax.set_ylabel("Zero-Shot eICU-CRD AUROC")
    ax.set_title("Frozen External Validation (207 Unseen Hospitals, 25 Features)")
    for b, v, sd in zip(bars, m7, s7):
        ax.text(b.get_x() + b.get_width() / 2, v + sd + 0.002, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8)
    ax.grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.5); ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_external_val.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
