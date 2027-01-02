#!/usr/bin/env python3
"""Write Table (cohort characteristics) to paper/tables/cohort_table.tex.

Run after re-extracting both cohorts. Reads only the local caches.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MIMIC = ROOT / "data/cache/mimic_iv_cohort.csv"
EICU = ROOT / "data/cache/eicu_cohort_processed.csv"
OUT = ROOT / "paper/tables/cohort_table.tex"

UNITS = {
    "Medical Intensive Care Unit (MICU)": "MICU",
    "Cardiac Vascular Intensive Care Unit (CVICU)": "CVICU",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)": "MICU/SICU",
    "Surgical Intensive Care Unit (SICU)": "SICU",
    "Trauma SICU (TSICU)": "TSICU",
    "Coronary Care Unit (CCU)": "CCU",
    "Neuro Surgical Intensive Care Unit (Neuro SICU)": "Neuro SICU",
}


def row(name, d):
    q1, med, q3 = d["age"].quantile([0.25, 0.5, 0.75])
    deaths = int(d["hospital_expire_flag"].sum())
    return (f"{name} & {len(d):,} & {deaths:,} ({100 * deaths / len(d):.1f}) & "
            f"{med:.0f} ({q1:.0f}--{q3:.0f}) & {100 * d['gender_M'].mean():.1f} \\\\")


def main():
    m, e = pd.read_csv(MIMIC), pd.read_csv(EICU)
    missing = set(UNITS) - set(m["first_careunit"])
    if missing:
        sys.exit(f"Unit names not found in the cache: {missing}")
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Cohort & Stays & Deaths (\%) & Age, median (IQR) & Male (\%) \\", r"\midrule",
             row("MIMIC-IV, all", m)]
    lines += [row(r"\quad " + short, m[m["first_careunit"] == full]) for full, short in UNITS.items()]
    other = m[~m["first_careunit"].isin(UNITS)]
    if len(other):
        lines.append(row(r"\quad Other units (not clients)", other))
    lines += [r"\midrule", row("eICU-CRD (external)", e), r"\bottomrule", r"\end{tabular}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(OUT.read_text())
    print(f"eICU hospitals: {e['hospitalid'].nunique()}")
    cols = [c for c in m.columns if c in e.columns and c not in ("hospital_expire_flag", "gender_M")]
    zeros = pd.DataFrame({"MIMIC % zero": (m[cols] == 0).mean() * 100,
                          "eICU % zero": (e[cols] == 0).mean() * 100}).round(1)
    print("\nShare of zero (missing) values per feature. Send this output for checking:")
    print(zeros.to_string())


if __name__ == "__main__":
    main()
