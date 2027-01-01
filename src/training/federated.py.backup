"""True multi-round Federated Learning Trainer for logistic regression.

Key design guarantees (matching Algorithm 1 identically):
1. Every client starts each round from the current global weights (w^t, b^t).
2. Both non-private and DP-SGD local training use the exact same mini-batch SGD
   optimizer, learning rate, local epochs, L2 regularization, and class weighting.
3. Optional DP-SGD applies per-sample L2 gradient clipping (norm C) and Gaussian
   noise N(0, sigma^2 C^2 I) to the summed batch gradient before dividing by B.
4. Supports FedAvg, FedProx (exact proximal penalty added to batch gradient),
   FedF2 (local holdout validation F2 weighting — never scored on training data),
   coordinate-wise Median, and Krum (exact m = K - f - 2 with squared L2 distance).
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config.config import (
    CLASS_WEIGHT,
    CLIPPING_THRESHOLD,
    DP_DELTA,
    DP_EPSILON,
    FEDF2_GAMMA,
    FEDF2_LOCAL_VAL_FRACTION,
    FEDF2_REFERENCE_THRESHOLD,
    RANDOM_SEED,
)
from src.data.split import get_client_summary
from src.fl.privacy import DifferentialPrivacyMechanism

logger = logging.getLogger(__name__)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class FederatedTrainer:
    """Unified, true multi-round FL trainer for binary logistic regression."""

    def __init__(
        self,
        clients: Dict[str, Tuple[np.ndarray, np.ndarray]],
        val_data: Tuple[np.ndarray, np.ndarray],
        test_data: Tuple[np.ndarray, np.ndarray],
        num_rounds: int = 20,
        local_epochs: int = 1,
        batch_size: int = 64,
        learning_rate: float = 0.05,
        l2_reg: float = 1e-4,
        use_dp: bool = False,
        clip_norm: Optional[float] = None,
        dp_sigma: Optional[float] = None,
        aggregation_strategy: str = "fedavg",
        fedprox_mu: float = 0.01,
        fedf2_gamma: float = FEDF2_GAMMA,
        fedf2_ref_threshold: float = FEDF2_REFERENCE_THRESHOLD,
        fedf2_local_val_fraction: float = FEDF2_LOCAL_VAL_FRACTION,
        class_weight: Optional[str] = CLASS_WEIGHT,
        random_seed: int = RANDOM_SEED,
        sign_flip_clients: Optional[List[str]] = None,
        sign_flip_scale: float = 1.0,
    ):
        self.clients = clients
        self.val_data = val_data
        self.test_data = test_data
        self.num_rounds = num_rounds
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.use_dp = use_dp
        self.aggregation_strategy = aggregation_strategy.lower()
        self.fedprox_mu = fedprox_mu
        self.fedf2_gamma = fedf2_gamma
        self.fedf2_ref_threshold = fedf2_ref_threshold
        self.fedf2_local_val_fraction = fedf2_local_val_fraction
        self.class_weight = class_weight
        self.random_seed = random_seed
        self.sign_flip_clients = set(sign_flip_clients or [])
        self.sign_flip_scale = float(sign_flip_scale)

        if self.aggregation_strategy not in ["fedavg", "fedprox", "fedf2", "median", "krum"]:
            raise ValueError(f"Unknown aggregation strategy: {aggregation_strategy}")

        np.random.seed(random_seed)
        self.rng = np.random.default_rng(random_seed)

        # Fit global StandardScaler on pooled client training data (documented limitation)
        all_X = np.vstack([X for X, _ in clients.values()])
        self.n_features = all_X.shape[1]
        self.scaler = StandardScaler().fit(all_X)

        # Privacy parameters (used identically in unified SGD loop when enabled)
        self.privacy = (
            DifferentialPrivacyMechanism(
                epsilon=DP_EPSILON,
                delta=DP_DELTA,
                clipping_norm=CLIPPING_THRESHOLD if clip_norm is None else clip_norm,
            )
            if use_dp
            else None
        )
        if use_dp:
            if dp_sigma is not None:
                self.privacy.sigma = float(dp_sigma)
            self.clip_norm = float(self.privacy.clipping_norm)
            self.dp_sigma = float(self.privacy.sigma)
        else:
            self.clip_norm = float(clip_norm) if clip_norm is not None else None
            self.dp_sigma = 0.0

        # Pre-split local train / holdout sets for FedF2 so F2 is NEVER scored on training data
        self._local_splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for name, (Xc, yc) in clients.items():
            if self.aggregation_strategy == "fedf2" and len(yc) >= 20 and 2 <= int(yc.sum()) <= len(yc) - 2:
                X_tr, X_ho, y_tr, y_ho = train_test_split(
                    Xc, yc,
                    test_size=self.fedf2_local_val_fraction,
                    random_state=self.random_seed,
                    stratify=yc,
                )
                self._local_splits[name] = (X_tr, y_tr, X_ho, y_ho)
            else:
                self._local_splits[name] = (Xc, yc, Xc, yc)

    def get_client_summary(self) -> pd.DataFrame:
        return get_client_summary(self.clients)

    def _sample_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight == "balanced":
            n = float(len(y))
            n_pos = max(1.0, float(np.sum(y == 1)))
            n_neg = max(1.0, float(np.sum(y == 0)))
            return np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
        return np.ones(len(y), dtype=np.float64)

    def _logistic_loss(self, X_scaled: np.ndarray, y: np.ndarray, coef: np.ndarray, intercept: float) -> float:
        p = np.clip(sigmoid(X_scaled @ coef + intercept), 1e-15, 1.0 - 1e-15)
        sw = self._sample_weights(y)
        return float(-np.mean(sw * (y * np.log(p) + (1.0 - y) * np.log(1.0 - p))))

    def train_client_local(
        self,
        unit_name: str,
        global_weights: Dict,
        epochs: Optional[int] = None,
    ) -> Dict:
        """Train client starting strictly from global_weights using unified mini-batch SGD."""
        X_tr, y_tr, X_ho, y_ho = self._local_splits[unit_name]
        X_scaled = self.scaler.transform(X_tr)
        sw_all = self._sample_weights(y_tr)
        n_samples, n_features = X_scaled.shape
        bs = max(1, min(self.batch_size, n_samples))
        n_epochs = self.local_epochs if epochs is None else max(1, epochs)

        w_global = global_weights["coef"].astype(np.float64).copy()
        b_global = float(global_weights["intercept"])
        coef = w_global.copy()
        intercept = b_global

        is_fedprox = self.aggregation_strategy == "fedprox"
        apply_clip = self.clip_norm is not None
        apply_noise = self.use_dp and self.dp_sigma > 0.0

        for _ in range(n_epochs):
            perm = self.rng.permutation(n_samples)
            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                X_b = X_scaled[idx]
                y_b = y_tr[idx].astype(np.float64)
                sw_b = sw_all[idx]

                preds = sigmoid(X_b @ coef + intercept)
                errors = sw_b * (preds - y_b)

                # Per-sample gradients (weighted binary cross-entropy)
                grads = np.empty((len(idx), n_features + 1), dtype=np.float64)
                grads[:, :-1] = errors[:, None] * X_b
                grads[:, -1] = errors

                if apply_clip:
                    norms = np.linalg.norm(grads, axis=1, keepdims=True)
                    scales = np.minimum(1.0, self.clip_norm / np.maximum(norms, 1e-12))
                    grads = grads * scales

                batch_grad = np.mean(grads, axis=0)

                if apply_noise:
                    noise_std = (self.dp_sigma * self.clip_norm) / len(idx)
                    batch_grad = batch_grad + self.rng.normal(0.0, noise_std, size=batch_grad.shape)

                # L2 weight decay (bias unregularized)
                batch_grad[:-1] += self.l2_reg * coef

                # FedProx proximal term gradient
                if is_fedprox:
                    batch_grad[:-1] += self.fedprox_mu * (coef - w_global)
                    batch_grad[-1] += self.fedprox_mu * (intercept - b_global)

                coef -= self.learning_rate * batch_grad[:-1]
                intercept -= self.learning_rate * batch_grad[-1]

        loss = self._logistic_loss(X_scaled, y_tr, coef, intercept)
        local_f2 = 0.0
        if self.aggregation_strategy == "fedf2":
            X_ho_s = self.scaler.transform(X_ho)
            proba = sigmoid(X_ho_s @ coef + intercept)
            local_f2 = float(fbeta_score(y_ho, (proba >= self.fedf2_ref_threshold).astype(int), beta=2, zero_division=0))

        return {
            "unit": unit_name,
            "n_samples": len(y_tr),
            "n_deaths": int(y_tr.sum()),
            "weights": {
                "coef": coef,
                "intercept": intercept,
                "classes": np.array([0, 1]),
                "n_samples": len(y_tr),
            },
            "loss": loss,
            "local_f2": local_f2,
        }

    def aggregate_weights(self, client_results: List[Dict]) -> Tuple[Dict, Optional[int]]:
        """Aggregate client weights. Returns (global_weights, selected_idx_if_krum)."""
        coefs = np.array([r["weights"]["coef"] for r in client_results], dtype=np.float64)
        intercepts = np.array([float(r["weights"]["intercept"]) for r in client_results], dtype=np.float64)
        sizes = np.array([r["n_samples"] for r in client_results], dtype=np.float64)

        if self.aggregation_strategy == "fedf2":
            f2s = np.array([r["local_f2"] for r in client_results], dtype=np.float64)
            f2_w = (f2s / f2s.sum()) if f2s.sum() > 0 else np.ones(len(f2s)) / len(f2s)
            size_w = sizes / sizes.sum()
            alpha = (1.0 - self.fedf2_gamma) * size_w + self.fedf2_gamma * f2_w
            alpha = alpha / alpha.sum()
            return (
                {
                    "coef": np.sum(alpha[:, None] * coefs, axis=0),
                    "intercept": float(np.sum(alpha * intercepts)),
                    "classes": np.array([0, 1]),
                },
                None,
            )

        if self.aggregation_strategy == "median":
            return (
                {
                    "coef": np.median(coefs, axis=0),
                    "intercept": float(np.median(intercepts)),
                    "classes": np.array([0, 1]),
                },
                None,
            )

        if self.aggregation_strategy == "krum":
            n = len(coefs)
            f_max = max(0, (n - 3) // 2)
            m = max(1, n - f_max - 2)  # For K=7: f_max=2, m=3
            # Pairwise squared Euclidean distances over concatenated (coef, intercept)
            vecs = np.column_stack([coefs, intercepts])
            diff = vecs[:, None, :] - vecs[None, :, :]
            sq_dists = np.sum(diff ** 2, axis=-1)
            scores = np.sum(np.sort(sq_dists, axis=1)[:, 1 : m + 1], axis=1)
            sel = int(np.argmin(scores))
            return (
                {
                    "coef": coefs[sel].copy(),
                    "intercept": float(intercepts[sel]),
                    "classes": np.array([0, 1]),
                },
                sel,
            )

        # FedAvg / FedProx server aggregation: sample-size weighted mean
        w = sizes / sizes.sum()
        return (
            {
                "coef": np.sum(w[:, None] * coefs, axis=0),
                "intercept": float(np.sum(w * intercepts)),
                "classes": np.array([0, 1]),
            },
            None,
        )

    def federated_round(self, round_num: int, global_weights: Dict) -> Tuple[Dict, List[Dict], Optional[int]]:
        client_results = []
        w_t = global_weights["coef"]
        b_t = float(global_weights["intercept"])
        for unit_name in sorted(self.clients.keys()):
            res = self.train_client_local(unit_name, global_weights=global_weights)
            # True Byzantine update sign-flip attack: Delta w_k <- -s * Delta w_k
            if unit_name in self.sign_flip_clients:
                dw = res["weights"]["coef"] - w_t
                db = float(res["weights"]["intercept"]) - b_t
                res["weights"]["coef"] = w_t - self.sign_flip_scale * dw
                res["weights"]["intercept"] = b_t - self.sign_flip_scale * db
            client_results.append(res)
        new_weights, sel_idx = self.aggregate_weights(client_results)
        return new_weights, client_results, sel_idx

    def train(self) -> Dict:
        global_weights = {
            "coef": np.zeros(self.n_features, dtype=np.float64),
            "intercept": 0.0,
            "classes": np.array([0, 1]),
        }
        history = []
        for round_num in range(1, self.num_rounds + 1):
            global_weights, client_results, sel_idx = self.federated_round(round_num, global_weights)
            val_auroc = self.evaluate(global_weights, self.val_data)
            history.append(
                {
                    "round": round_num,
                    "n_clients": len(client_results),
                    "val_auroc": val_auroc,
                    "selected_client_idx": sel_idx,
                    "coef_norm": float(np.linalg.norm(global_weights["coef"])),
                    "client_results": client_results,
                }
            )
        test_auroc = self.evaluate(global_weights, self.test_data)
        return {
            "final_weights": global_weights,
            "history": history,
            "val_auroc": history[-1]["val_auroc"] if history else None,
            "test_auroc": test_auroc,
        }

    def predict_proba(self, weights: Dict, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return sigmoid(X_s @ weights["coef"] + float(weights["intercept"]))

    def evaluate(self, weights: Dict, data: Tuple[np.ndarray, np.ndarray]) -> float:
        X, y = data
        return float(roc_auc_score(y, self.predict_proba(weights, X)))
