"""Missing values are stored as 0. Fill them with MIMIC-IV training medians."""
import numpy as np

# Columns where 0 is a real value, not "missing"
ZERO_IS_VALID = {"age", "gender_M", "admission_emergency", "insurance_medicare"}


def train_medians(X_train, names):
    medians = np.zeros(X_train.shape[1])
    for j, name in enumerate(names):
        if name in ZERO_IS_VALID:
            continue
        seen = X_train[:, j][(X_train[:, j] != 0) & np.isfinite(X_train[:, j])]
        if seen.size:
            medians[j] = np.median(seen)
    return medians


def fill_missing(X, medians, names):
    out = np.nan_to_num(np.array(X, dtype=float), nan=0.0)
    for j, name in enumerate(names):
        if name not in ZERO_IS_VALID:
            out[out[:, j] == 0, j] = medians[j]
    return out


def impute_pair(X_mimic, X_eicu, train_idx, names):
    """Impute both databases with medians from the MIMIC-IV training rows only."""
    med = train_medians(X_mimic[train_idx], names)
    return fill_missing(X_mimic, med, names), fill_missing(X_eicu, med, names)
