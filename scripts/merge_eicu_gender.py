#!/usr/bin/env python3
"""Merge gender_M from the eICU-CRD patient table into cached eICU cohorts.

Usage:
    python scripts/merge_eicu_gender.py --patient-csv data/patient.csv

Requires only the credentialed eICU-CRD `patient` table (columns:
`patientunitstayid`, `gender`). Never commits patient data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge gender_M into cached eICU-CRD CSVs.")
    parser.add_argument(
        "--patient-csv",
        type=Path,
        default=Path("data/patient.csv"),
        help="Path to eICU-CRD patient.csv (or patient.csv.gz).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        type=Path,
        default=[Path("data/cache/eicu_cohort.csv"), Path("data/cache/eicu_cohort_processed.csv")],
        help="Cached eICU CSV files to update in place.",
    )
    args = parser.parse_args()

    patient_df = pd.read_csv(args.patient_csv, usecols=["patientunitstayid", "gender"])
    patient_df["gender_M"] = (
        patient_df["gender"].astype(str).str.strip().str.upper().isin(["M", "MALE"]).astype(float)
    )
    gender_map = patient_df[["patientunitstayid", "gender_M"]].drop_duplicates("patientunitstayid")

    for target in args.targets:
        if not target.exists():
            print(f"Skipping missing target: {target}")
            continue
        cohort = pd.read_csv(target)
        n_before = len(cohort)
        merged = cohort.drop(columns=["gender_M"], errors="ignore").merge(
            gender_map, on="patientunitstayid", how="left"
        )
        matched = int(merged["gender_M"].notna().sum())
        merged["gender_M"] = merged["gender_M"].fillna(0.0)
        assert len(merged) == n_before, f"Row count changed for {target}: {n_before} -> {len(merged)}"
        merged.to_csv(target, index=False)
        print(
            f"Updated {target}: matched={matched}/{n_before}, "
            f"gender_M mean={merged['gender_M'].mean():.4f} (n_male={int(merged['gender_M'].sum())})"
        )


if __name__ == "__main__":
    main()
