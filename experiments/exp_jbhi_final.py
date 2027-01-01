#!/usr/bin/env python
"""Final JBHI Readiness Experiments:
1. True frozen external validation: MIMIC-IV -> eICU-CRD (131,517 patients, 207 hospitals)
2. Multi-epsilon DP-utility-robustness Pareto sweep (FedAvg, Median, Krum; clean & LF-3)
3. Unified 5-seed Table I metrics (Centralized, Local-only, all 5 rules, DP-SGD) with Recall/Precision
4. Generate figure_dp_pareto.pdf
"""
import sys
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import comb, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.config.config as _cfg
from src.data.loader import load_dataset_with_df
from src.data.split import distribute_by_care_unit
from src.training.federated import FederatedTrainer
from src.evaluation.metrics import calculate_expected_calibration_error

logging.basicConfig(level=logging.WARNING)

SEEDS = [42, 123, 456, 789, 1000]
DP_SEEDS = [42, 123, 456]
ROUNDS = 5  # Original value - 10 rounds caused performance degradation
OUT_DIR = Path("results/plots")
PAPER_FIG_DIR = Path("paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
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
    'legend.fontsize': 8.2,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})


def rdp_sgm(q, sigma, alpha):
    terms = []
    for j in range(alpha + 1):
        t = np.log(comb(alpha, j, exact=False))
        if j > 0:
            t += j * np.log(q)
        if alpha - j > 0:
            t += (alpha - j) * np.log(1 - q)
        t += (j * (j - 1)) / (2.0 * sigma * sigma)
        terms.append(t)
    return logsumexp(terms) / (alpha - 1)


def compute_rdp_eps(q, sigma, steps, delta=1e-5):
    best = float('inf')
    for a in range(2, 65):
        eps = steps * rdp_sgm(q, sigma, a) + np.log(1.0 / delta) / (a - 1)
        if eps < best:
            best = eps
    return best


def find_sigma_for_eps(target_eps, q, steps, delta=1e-5):
    lo, hi = 0.35, 10.0
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if compute_rdp_eps(q, mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


def platt_scale(w, scaler, X_val, y_val, X_eval):
    vs = scaler.transform(X_val)
    es = scaler.transform(X_eval)
    lv = np.clip(vs @ w['coef'] + w['intercept'], -30.0, 30.0)
    le = np.clip(es @ w['coef'] + w['intercept'], -30.0, 30.0)
    p = LogisticRegression(max_iter=1000, random_state=0).fit(lv.reshape(-1, 1), y_val)
    return p.predict_proba(le.reshape(-1, 1))[:, 1]


def poison_label_flip(clean_clients, num_mal, seed):
    poisoned = dict(clean_clients)
    names = sorted(poisoned.keys())
    rng = np.random.default_rng(seed)
    for i in rng.choice(len(names), min(num_mal, len(names)), replace=False):
        Xc, yc = poisoned[names[i]]
        yp = 1 - yc.copy()
        if len(np.unique(yp)) < 2:
            yp[0] = 1 - yp[0]
        poisoned[names[i]] = (Xc, yp)
    return poisoned


def _load_and_prep_external_data():
    """Load MIMIC-IV and eICU-CRD datasets and extract shared features"""
    m_df = pd.read_csv("data/cache/mimic_iv_cohort.csv")
    e_df = pd.read_csv("data/cache/eicu_cohort_processed.csv")

    meta = {'subject_id', 'hadm_id', 'stay_id', 'first_careunit', 'hospital_expire_flag',
            'patientunitstayid', 'patient_id', 'hospitalid', 'unittype'}
    shared = sorted((set(m_df.columns) & set(e_df.columns)) - meta)
    active_shared = [c for c in shared if m_df[c].std() > 0]
    
    print(f"  Shared features: {len(shared)}, active in MIMIC-IV: {len(active_shared)}")
    print(f"  eICU cohort: {len(e_df):,} admissions, {e_df['hospitalid'].nunique()} hospitals, mortality={e_df['hospital_expire_flag'].mean():.3%}")

    Xm = m_df[active_shared].fillna(0.0).values
    ym = m_df['hospital_expire_flag'].values.astype(int)
    Xe = e_df[active_shared].fillna(0.0).values
    ye = e_df['hospital_expire_flag'].values.astype(int)
    
    top7 = e_df['hospitalid'].value_counts().head(7).index.tolist()
    
    return m_df, e_df, Xm, ym, Xe, ye, top7


def _eval_centralized_external(s, Xm, ym, Xe, ye, tr, te):
    """Evaluate centralized LR on external validation"""
    sc = StandardScaler().fit(Xm[tr])
    clf = LogisticRegression(max_iter=2000, random_state=s, class_weight='balanced').fit(sc.transform(Xm[tr]), ym[tr])
    pe_cent = clf.predict_proba(sc.transform(Xe))[:, 1]
    
    return {
        'seed': s, 'model': 'Centralized LR',
        'eicu_auroc': float(roc_auc_score(ye, pe_cent)),
        'eicu_auprc': float(average_precision_score(ye, pe_cent)),
        'mimic_auroc': float(roc_auc_score(ym[te], clf.predict_proba(sc.transform(Xm[te]))[:, 1]))
    }


def _eval_federated_external(label, strat, s, clean, Xm, ym, Xe, ye, e_df, top7, va, te):
    """Evaluate federated model on external validation"""
    trnr = FederatedTrainer(clean, (Xm[va], ym[va]), (Xm[te], ym[te]),
                            num_rounds=ROUNDS, learning_rate=0.01, use_dp=False,
                            aggregation_strategy=strat, random_seed=s)
    out = trnr.train()
    w = out['final_weights']
    
    pe_raw = 1.0 / (1.0 + np.exp(-np.clip(trnr.scaler.transform(Xe) @ w['coef'] + w['intercept'], -30.0, 30.0)))
    pe_cal = platt_scale(w, trnr.scaler, Xm[va], ym[va], Xe)
    
    rec = {
        'seed': s, 'model': label,
        'mimic_auroc': float(out['test_auroc']),
        'eicu_auroc': float(roc_auc_score(ye, pe_raw)),
        'eicu_auprc': float(average_precision_score(ye, pe_raw)),
        'eicu_ece_mimic_platt': float(calculate_expected_calibration_error(ye, pe_cal)),
    }
    
    if s == 42 and label == 'FedAvg':
        h_aucs = [float(roc_auc_score(ye[e_df['hospitalid'] == h], pe_raw[e_df['hospitalid'] == h])) for h in top7]
        print(f"  Seed-42 FedAvg zero-shot across top-7 eICU hospitals: min={min(h_aucs):.4f}, max={max(h_aucs):.4f}, mean={np.mean(h_aucs):.4f}")
    
    return rec


def run_external_validation():
    print("[1/3] True frozen external validation: MIMIC-IV -> eICU-CRD...")
    m_df, e_df, Xm, ym, Xe, ye, top7 = _load_and_prep_external_data()

    rows = []
    for s in SEEDS:
        idx = np.arange(len(ym))
        tr, tmp = train_test_split(idx, test_size=0.30, random_state=s, stratify=ym)
        va, te = train_test_split(tmp, test_size=0.50, random_state=s, stratify=ym[tmp])
        clean = distribute_by_care_unit(Xm[tr], ym[tr], m_df.iloc[tr]['first_careunit'], min_patients_per_unit=100)
        
        rows.append(_eval_centralized_external(s, Xm, ym, Xe, ye, tr, te))
        
        for label, strat in [('FedAvg', 'fedavg'), ('Median', 'median'), ('Krum', 'krum')]:
            rows.append(_eval_federated_external(label, strat, s, clean, Xm, ym, Xe, ye, e_df, top7, va, te))

    ext_df = pd.DataFrame(rows)
    ext_df.to_csv(OUT_DIR / "exp_external_val_frozen_mimic_to_eicu.csv", index=False)
    print("\nFrozen External Validation (MIMIC-IV -> 131,517 eICU-CRD, 5 seeds):")
    print(ext_df.groupby('model')[['mimic_auroc', 'eicu_auroc', 'eicu_auprc']].agg(['mean', 'std']).to_string())
    return ext_df


def _run_single_dp_config(eps, sig, scen_name, cls_set, strat, s, X, y, va, te):
    """Run single DP configuration and return metrics"""
    use_dp = np.isfinite(eps)
    trnr = FederatedTrainer(cls_set, (X[va], y[va]), (X[te], y[te]),
                            num_rounds=ROUNDS, learning_rate=0.01, use_dp=use_dp,
                            aggregation_strategy=strat, random_seed=s)
    if use_dp:
        trnr.privacy.sigma = sig
    
    out = trnr.train()
    p_cal = platt_scale(out['final_weights'], trnr.scaler, X[va], y[va], X[te])
    
    return {
        'seed': s, 'epsilon': eps, 'sigma': sig,
        'scenario': scen_name, 'strategy': strat,
        'auroc': float(roc_auc_score(y[te], p_cal)),
        'brier': float(brier_score_loss(y[te], p_cal)),
        'ece': float(calculate_expected_calibration_error(y[te], p_cal)),
    }


def _prepare_dp_configs(q, steps, delta):
    """Prepare epsilon-sigma configurations for DP sweep"""
    configs = [
        (0.22, 4.798526),
        (1.0, find_sigma_for_eps(1.0, q, steps, delta)),
        (3.0, find_sigma_for_eps(3.0, q, steps, delta)),
        (8.0, find_sigma_for_eps(8.0, q, steps, delta)),
        (float('inf'), 0.0),
    ]
    for eps, sig in configs:
        if sig > 0:
            print(f"  Target eps={eps:4.2f} -> sigma={sig:.4f} (verified RDP eps={compute_rdp_eps(q, sig, steps, delta):.4f})")
    return configs


def _run_dp_sweep_for_seed(s, configs, df, X, y):
    """Run full DP sweep for one random seed"""
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, random_state=s, stratify=y)
    va, te = train_test_split(tmp, test_size=0.50, random_state=s, stratify=y[tmp])
    clean = distribute_by_care_unit(X[tr], y[tr], df.iloc[tr]['first_careunit'], min_patients_per_unit=100)
    lf3 = poison_label_flip(clean, 3, s)
    
    rows = []
    strategies = [('FedAvg', 'fedavg'), ('Median', 'median'), ('Krum', 'krum')]
    scenarios = [('clean', clean), ('label-flip-3', lf3)]
    
    for eps, sig in configs:
        for scen_name, cls_set in scenarios:
            for label, strat in strategies:
                result = _run_single_dp_config(eps, sig, scen_name, cls_set, strat, s, X, y, va, te)
                rows.append(result)
    
    return rows


def run_dp_pareto_sweep():
    print("\n[2/3] Multi-epsilon DP-utility-robustness Pareto sweep (3 seeds)...")
    t0 = time.time()
    df, X, y = load_dataset_with_df(use_cache=True)
    n_k = 5967; B = 32; q = B / n_k; steps = ROUNDS * int(np.ceil(n_k / B)); delta = 1e-5

    configs = _prepare_dp_configs(q, steps, delta)
    
    rows = []
    for s in DP_SEEDS:
        seed_rows = _run_dp_sweep_for_seed(s, configs, df, X, y)
        rows.extend(seed_rows)
        print(f"  sweep seed {s} done ({time.time()-t0:.1f}s)")

    sw_df = pd.DataFrame(rows)
    sw_df.to_csv(OUT_DIR / "exp_dp_pareto_sweep.csv", index=False)

    _plot_dp_pareto_curves(sw_df)
    
    print("\nDP Pareto sweep summary (mean AUROC):")
    print(sw_df.groupby(['scenario', 'epsilon', 'strategy'])['auroc'].mean().unstack().to_string())
    return sw_df


def _plot_dp_pareto_curves(sw_df):
    """Generate 2-panel DP Pareto curve figure"""
    eps_vals = [0.22, 1.0, 3.0, 8.0]
    x_pos = list(range(len(eps_vals) + 1))
    x_labels = [r"$\epsilon{=}0.22$", r"$\epsilon{=}1.0$", r"$\epsilon{=}3.0$", r"$\epsilon{=}8.0$", r"$\infty$ (No DP)"]
    colors = {'FedAvg': '#1A365D', 'Median': '#2C7A7B', 'Krum': '#D69E2E'}
    markers = {'FedAvg': 'o', 'Median': 's', 'Krum': '^'}

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), sharey=True)
    for ax, scen, title in zip(axes, ['clean', 'label-flip-3'],
                               ['Clean (0 Malicious Clients)', 'Label-Flip Attack (3/7 Malicious)']):
        for st in ['FedAvg', 'Median', 'Krum']:
            sub = sw_df[(sw_df['scenario'] == scen) & (sw_df['strategy'] == st)]
            means, stds = [], []
            for ev in eps_vals + [float('inf')]:
                g = sub[sub['epsilon'] == ev]['auroc']
                means.append(g.mean()); stds.append(g.std(ddof=1))
            ax.errorbar(x_pos, means, yerr=stds, marker=markers[st], color=colors[st],
                        linewidth=1.6, markersize=6, capsize=3, label=st)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_title(title)
        ax.set_xlabel(r"Privacy Budget ($\delta=10^{-5}$, RDP Accounting)")
        ax.set_ylim(0.50, 0.92)
        ax.grid(True, axis='y', color='#E2E8F0', linestyle='--', linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[0].set_ylabel("Test AUROC (mean ± SD, 3 seeds)")
    axes[0].legend(loc='lower right', frameon=True, facecolor='white', edgecolor='none')

    fig.tight_layout()
    fig.savefig(PAPER_FIG_DIR / "figure_dp_pareto.pdf", bbox_inches='tight')
    plt.close(fig)


def run_unified_table1():
    print("\n[3/3] Unified 5-seed Table I summary (with Recall & Precision at matched ~85% sensitivity and tau=0.39)...")
    df, X, y = load_dataset_with_df(use_cache=True)
    rows = []
    for s in SEEDS:
        idx = np.arange(len(y))
        tr, tmp = train_test_split(idx, test_size=0.30, random_state=s, stratify=y)
        va, te = train_test_split(tmp, test_size=0.50, random_state=s, stratify=y[tmp])
        clean = distribute_by_care_unit(X[tr], y[tr], df.iloc[tr]['first_careunit'], min_patients_per_unit=100)
        sc = StandardScaler().fit(X[tr])

        # Centralized LR
        clf = LogisticRegression(max_iter=2000, random_state=s, class_weight='balanced').fit(sc.transform(X[tr]), y[tr])
        p_c = clf.predict_proba(sc.transform(X[te]))[:, 1]
        rows.append({'seed': s, 'config': 'Centralized LR',
                     'auroc': roc_auc_score(y[te], p_c),
                     'auprc': average_precision_score(y[te], p_c),
                     'recall_39': recall_score(y[te], (p_c >= 0.39).astype(int)),
                     'prec_39': precision_score(y[te], (p_c >= 0.39).astype(int))})

        # Federated rules + DP-SGD
        specs = [('FedAvg', 'fedavg', False, {}),
                 ('FedProx (μ=0.01)', 'fedprox', False, {'fedprox_mu': 0.01}),
                 ('FedF2 (γ=0.5)', 'fedf2', False, {'fedf2_gamma': 0.5}),
                 ('Median', 'median', False, {}),
                 ('Krum', 'krum', False, {}),
                 ('FedAvg + DP-SGD', 'fedavg', True, {})]
        for label, strat, use_dp, kw in specs:
            trnr = FederatedTrainer(clean, (X[va], y[va]), (X[te], y[te]),
                                    num_rounds=ROUNDS, learning_rate=0.01, use_dp=use_dp,
                                    aggregation_strategy=strat, random_seed=s, **kw)
            out = trnr.train()
            p = platt_scale(out['final_weights'], trnr.scaler, X[va], y[va], X[te])
            rows.append({'seed': s, 'config': label,
                         'auroc': roc_auc_score(y[te], p),
                         'auprc': average_precision_score(y[te], p),
                         'recall_39': recall_score(y[te], (p >= 0.39).astype(int)),
                         'prec_39': precision_score(y[te], (p >= 0.39).astype(int))})

    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT_DIR / "exp_table1_unified_5seed.csv", index=False)
    print("\nUnified 5-seed Table I:")
    print(t1.groupby('config')[['auroc', 'auprc', 'recall_39', 'prec_39']].agg(['mean', 'std']).to_string())
    return t1


def main():
    run_external_validation()
    run_dp_pareto_sweep()
    run_unified_table1()
    print("\n✅ ALL FINAL JBHI EXPERIMENTS COMPLETE")


if __name__ == '__main__':
    main()
