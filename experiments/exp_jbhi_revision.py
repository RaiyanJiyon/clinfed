#!/usr/bin/env python
"""JBHI Revision Experiments:
1. 5-seed Byzantine robustness with fixed convex FedProx & exact Krum (8 scenarios x 5 rules)
2. Joint DP-SGD + Byzantine-robust aggregation (FedAvg, Median, Krum) under clean & label-flip
3. Calibrated DP-SGD vs calibrated non-private baseline (5 seeds) for Fig. 7
4. Clean, publication-grade robustness_comprehensive_comparison.pdf & figure5_privacy_tradeoff.pdf
"""
import sys
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LogisticRegression as _LR
from sklearn.metrics import roc_auc_score, brier_score_loss, recall_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset_with_df
from src.data.split import distribute_by_care_unit
from src.training.federated import FederatedTrainer
from src.evaluation.metrics import calculate_expected_calibration_error

logging.basicConfig(level=logging.WARNING)

SEEDS = [42, 123, 456, 789, 1000]
DP_SEEDS = [42, 123, 456]  # 3 seeds for slower per-sample DP-SGD joint grid
ROUNDS = 5
THRESHOLD = 0.39
OUT_CSV_DIR = Path("results/plots")
PAPER_FIG_DIR = Path("paper/figures")
OUT_CSV_DIR.mkdir(parents=True, exist_ok=True)
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'Liberation Serif'],
    'font.size': 9.5,
    'axes.labelsize': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.5,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def platt_calibrate(weights, scaler, X_val, y_val, X_test):
    vs = scaler.transform(X_val)
    ts = scaler.transform(X_test)
    lv = np.clip(vs @ weights['coef'] + weights['intercept'], -30.0, 30.0)
    lt = np.clip(ts @ weights['coef'] + weights['intercept'], -30.0, 30.0)
    platt = _LR(max_iter=1000, random_state=0)
    platt.fit(lv.reshape(-1, 1), y_val)
    return platt.predict_proba(lt.reshape(-1, 1))[:, 1]


def poison_clients(clean_clients, num_malicious, attack_type, seed):
    poisoned = dict(clean_clients)
    names = sorted(poisoned.keys())
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(names), min(num_malicious, len(names)), replace=False)
    for i in idx:
        name = names[i]
        Xc, yc = poisoned[name]
        yp = yc.copy()
        if attack_type == 'label_flip':
            yp = 1 - yp
        elif attack_type == 'sign_flip':
            n_flip = max(1, int(0.99 * len(yp)))
            fi = rng.choice(len(yp), n_flip, replace=False)
            yp[fi] = 1
        elif attack_type == 'adaptive':
            yp = 1 - yp
            n_flip = max(1, int(0.5 * len(yp)))
            fi = rng.choice(len(yp), n_flip, replace=False)
            yp[fi] = 1
        if len(np.unique(yp)) < 2:
            yp[0] = 1 - yp[0]
        poisoned[name] = (Xc, yp)
    return poisoned


def run_byzantine_5seed(df, X, y):
    print("[1/3] Running 5-seed Byzantine robustness (fixed FedProx & exact Krum)...")
    t0 = time.time()
    strategies = [
        ('FedAvg', 'fedavg', {}),
        ('FedProx', 'fedprox', {'fedprox_mu': 0.01}),
        ('Median', 'median', {}),
        ('Krum', 'krum', {}),
        ('FedF2', 'fedf2', {'fedf2_gamma': 0.5}),
    ]
    scenarios = [
        ('clean', 0, None),
        ('label-flip-1', 1, 'label_flip'),
        ('label-flip-2', 2, 'label_flip'),
        ('label-flip-3', 3, 'label_flip'),
        ('sign-flip-1', 1, 'sign_flip'),
        ('sign-flip-2', 2, 'sign_flip'),
        ('adaptive-1', 1, 'adaptive'),
        ('adaptive-2', 2, 'adaptive'),
    ]
    rows = []
    for seed in SEEDS:
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y)
        va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y[tmp])
        X_tr, y_tr, X_va, y_va, X_te, y_te = X[tr], y[tr], X[va], y[va], X[te], y[te]
        clean = distribute_by_care_unit(X_tr, y_tr, df.iloc[tr]['first_careunit'], min_patients_per_unit=100)

        for scen_name, n_mal, atk in scenarios:
            cls_set = clean if atk is None else poison_clients(clean, n_mal, atk, seed)
            for label, strat, kw in strategies:
                trainer = FederatedTrainer(
                    clients=cls_set, val_data=(X_va, y_va), test_data=(X_te, y_te),
                    num_rounds=ROUNDS, learning_rate=0.01, use_dp=False,
                    aggregation_strategy=strat, random_seed=seed, **kw
                )
                out = trainer.train()
                p_cal = platt_calibrate(out['final_weights'], trainer.scaler, X_va, y_va, X_te)
                auroc = float(roc_auc_score(y_te, p_cal))
                ece = float(calculate_expected_calibration_error(y_te, p_cal))
                rows.append({
                    'seed': seed, 'scenario': scen_name, 'num_malicious': n_mal,
                    'attack_type': atk or 'none', 'strategy': label,
                    'auroc': auroc, 'ece': ece
                })
        print(f"  seed {seed} done ({time.time()-t0:.1f}s)")

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_CSV_DIR / "exp_byzantine_5seed_fixed.csv", index=False)

    # Paired t-test: Median vs FedAvg under label-flip-3
    fa3 = res_df[(res_df['scenario'] == 'label-flip-3') & (res_df['strategy'] == 'FedAvg')].sort_values('seed')['auroc'].values
    md3 = res_df[(res_df['scenario'] == 'label-flip-3') & (res_df['strategy'] == 'Median')].sort_values('seed')['auroc'].values
    t_stat, p_val = stats.ttest_rel(md3, fa3)
    print(f"  Paired t-test Median vs FedAvg (label-flip-3): t={t_stat:.2f}, p={p_val:.2e}")

    summary = res_df.groupby(['scenario', 'strategy'])['auroc'].agg(['mean', 'std']).unstack()
    print("\n5-seed Byzantine AUROC summary (mean ± std):")
    for sc, _, _ in scenarios:
        line = f"  {sc:13s}: "
        for label, _, _ in strategies:
            m = summary.loc[sc, ('mean', label)]
            s = summary.loc[sc, ('std', label)]
            line += f"{label}={m:.4f}±{s:.4f}  "
        print(line)
    return res_df


def run_joint_dp_byzantine(df, X, y):
    print("\n[2/3] Running joint DP-SGD + Byzantine-robust aggregation (3 seeds)...")
    t0 = time.time()
    strategies = [('FedAvg', 'fedavg'), ('Median', 'median'), ('Krum', 'krum')]
    scenarios = [('clean', 0, None), ('label-flip-1', 1, 'label_flip'), ('label-flip-2', 2, 'label_flip'), ('label-flip-3', 3, 'label_flip')]
    rows = []
    for seed in DP_SEEDS:
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y)
        va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y[tmp])
        X_tr, y_tr, X_va, y_va, X_te, y_te = X[tr], y[tr], X[va], y[va], X[te], y[te]
        clean = distribute_by_care_unit(X_tr, y_tr, df.iloc[tr]['first_careunit'], min_patients_per_unit=100)

        for scen_name, n_mal, atk in scenarios:
            cls_set = clean if atk is None else poison_clients(clean, n_mal, atk, seed)
            for label, strat in strategies:
                trainer = FederatedTrainer(
                    clients=cls_set, val_data=(X_va, y_va), test_data=(X_te, y_te),
                    num_rounds=ROUNDS, learning_rate=0.01, use_dp=True,
                    aggregation_strategy=strat, random_seed=seed
                )
                out = trainer.train()
                p_cal = platt_calibrate(out['final_weights'], trainer.scaler, X_va, y_va, X_te)
                auroc = float(roc_auc_score(y_te, p_cal))
                brier = float(brier_score_loss(y_te, p_cal))
                ece = float(calculate_expected_calibration_error(y_te, p_cal))
                rows.append({
                    'seed': seed, 'scenario': scen_name, 'strategy': label,
                    'auroc': auroc, 'brier': brier, 'ece': ece, 'use_dp': True
                })
        print(f"  DP seed {seed} done ({time.time()-t0:.1f}s)")

    dp_df = pd.DataFrame(rows)
    dp_df.to_csv(OUT_CSV_DIR / "exp_joint_dp_byzantine.csv", index=False)

    print("\nJoint DP-SGD + Robust Aggregation AUROC (mean ± std, 3 seeds):")
    sum_dp = dp_df.groupby(['scenario', 'strategy'])['auroc'].agg(['mean', 'std']).unstack()
    for sc, _, _ in scenarios:
        line = f"  {sc:13s}: "
        for label, _ in strategies:
            m = sum_dp.loc[sc, ('mean', label)]
            s = sum_dp.loc[sc, ('std', label)]
            line += f"{label}={m:.4f}±{s:.4f}  "
        print(line)
    return dp_df


def run_calibrated_dp_comparison(df, X, y):
    print("\n[3/3] Running calibrated DP vs calibrated FedAvg (5 seeds) for Fig. 7...")
    rows = []
    for seed in SEEDS:
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y)
        va, te = train_test_split(tmp, test_size=0.50, random_state=seed, stratify=y[tmp])
        X_tr, y_tr, X_va, y_va, X_te, y_te = X[tr], y[tr], X[va], y[va], X[te], y[te]
        clean = distribute_by_care_unit(X_tr, y_tr, df.iloc[tr]['first_careunit'], min_patients_per_unit=100)

        for use_dp in [False, True]:
            trainer = FederatedTrainer(
                clients=clean, val_data=(X_va, y_va), test_data=(X_te, y_te),
                num_rounds=ROUNDS, learning_rate=0.01, use_dp=use_dp,
                aggregation_strategy='fedavg', random_seed=seed
            )
            out = trainer.train()
            p_cal = platt_calibrate(out['final_weights'], trainer.scaler, X_va, y_va, X_te)
            auroc = float(roc_auc_score(y_te, p_cal))
            brier = float(brier_score_loss(y_te, p_cal))
            ece = float(calculate_expected_calibration_error(y_te, p_cal))
            rows.append({'seed': seed, 'condition': 'DP-SGD (Platt)' if use_dp else 'FedAvg (Platt)',
                         'auroc': auroc, 'brier': brier, 'ece': ece})
    cal_df = pd.DataFrame(rows)
    cal_df.to_csv(OUT_CSV_DIR / "exp_dp_calibrated_5seed.csv", index=False)

    print("\nCalibrated DP vs Calibrated FedAvg (5 seeds):")
    print(cal_df.groupby('condition')[['auroc', 'brier', 'ece']].agg(['mean', 'std']).to_string())
    return cal_df


def plot_figures(byz_df, dp_byz_df, cal_df):
    # ── Figure 4: Clean 2-panel Byzantine Heatmap + Mean Loss ─────────────
    scen_order = ['clean', 'label-flip-1', 'label-flip-2', 'label-flip-3',
                  'sign-flip-1', 'sign-flip-2', 'adaptive-1', 'adaptive-2']
    scen_labels = ['Clean', 'LF-1', 'LF-2', 'LF-3', 'SF-1', 'SF-2', 'Ad-1', 'Ad-2']
    strat_order = ['FedAvg', 'FedProx', 'FedF2', 'Median', 'Krum']

    piv_m = byz_df.groupby(['scenario', 'strategy'])['auroc'].mean().unstack().loc[scen_order, strat_order]
    piv_s = byz_df.groupby(['scenario', 'strategy'])['auroc'].std().unstack().loc[scen_order, strat_order]

    annot = pd.DataFrame(index=scen_order, columns=strat_order, dtype=object)
    for sc in scen_order:
        for st in strat_order:
            annot.loc[sc, st] = f"{piv_m.loc[sc, st]:.3f}\n±{piv_s.loc[sc, st]:.3f}"

    clean_row = piv_m.loc['clean']
    mean_loss = ((clean_row - piv_m.iloc[1:]) / clean_row * 100.0).mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={'width_ratios': [1.65, 1.0]})
    sns.heatmap(
        piv_m.values, annot=annot.values, fmt="", cmap="YlGnBu", vmin=0.45, vmax=0.90,
        xticklabels=strat_order, yticklabels=scen_labels,
        cbar_kws={'label': 'Test AUROC'}, ax=axes[0], linewidths=0.5, linecolor='white',
        annot_kws={'fontsize': 7.5}
    )
    axes[0].set_title("5-Seed Test AUROC Across Attack Scenarios")
    axes[0].set_xlabel("Aggregation Rule")
    axes[0].set_ylabel("Scenario")

    bar_colors = ['#1A365D', '#2C7A7B', '#D69E2E', '#4A5568', '#718096']
    bars = axes[1].bar(strat_order, mean_loss.values, color=bar_colors, edgecolor='#2D3748', linewidth=0.5, width=0.55)
    axes[1].axhline(0, color='#4A5568', linewidth=0.8)
    for b, val in zip(bars, mean_loss.values):
        offset = 0.35 if val >= 0 else -0.65
        va = 'bottom' if val >= 0 else 'top'
        axes[1].text(b.get_x() + b.get_width() / 2, val + offset, f"{val:.1f}%", ha='center', va=va, fontsize=8.5)
    axes[1].set_title("Mean Relative AUROC Loss (7 Attacks)")
    axes[1].set_ylabel("Mean Loss vs. Clean (%)")
    axes[1].set_xlabel("Aggregation Rule")
    axes[1].set_ylim(min(0, mean_loss.min() - 2), mean_loss.max() + 5)
    axes[1].grid(True, axis='y', color='#E2E8F0', linestyle='--', linewidth=0.5)
    axes[1].set_axisbelow(True)
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    fig.tight_layout()
    fig.savefig(PAPER_FIG_DIR / "robustness_comprehensive_comparison.pdf", bbox_inches='tight')
    plt.close(fig)

    # ── Figure 7: Fair Calibrated DP vs Calibrated FedAvg (5 seeds) ───────
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharex=True)
    palette = {'FedAvg (Platt)': '#1A365D', 'DP-SGD (Platt)': '#D69E2E'}
    specs = [('auroc', 'AUROC', 'AUROC (Utility)'),
             ('brier', 'Brier Score', 'Brier Score (Lower Better)'),
             ('ece', 'ECE', 'ECE (Calibration Error)')]
    for ax, (col, ylabel, title) in zip(axes, specs):
        sns.boxplot(data=cal_df, x='condition', y=col, hue='condition', legend=False,
                    palette=palette, width=0.45, linewidth=0.9, fliersize=0, ax=ax)
        sns.stripplot(data=cal_df, x='condition', y=col, color='#2D3748', size=4, alpha=0.8, jitter=0.08, ax=ax)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.grid(True, axis='y', color='#E2E8F0', linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle(r"Calibrated DP-SGD ($\sigma=4.80$, $C=1.0$, $\delta=10^{-5}$; RDP $\epsilon\approx 0.22$) vs. Calibrated FedAvg (5 Seeds)", y=1.02, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(PAPER_FIG_DIR / "figure5_privacy_tradeoff.pdf", bbox_inches='tight')
    plt.close(fig)
    print("\n✓ Saved updated robustness_comprehensive_comparison.pdf and figure5_privacy_tradeoff.pdf")


def main():
    df, X, y = load_dataset_with_df(use_cache=True)
    byz_df = run_byzantine_5seed(df, X, y)
    dp_byz_df = run_joint_dp_byzantine(df, X, y)
    cal_df = run_calibrated_dp_comparison(df, X, y)
    plot_figures(byz_df, dp_byz_df, cal_df)
    print("\n✅ ALL JBHI REVISION EXPERIMENTS COMPLETE")


if __name__ == '__main__':
    main()
