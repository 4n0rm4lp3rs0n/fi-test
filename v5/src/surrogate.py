"""Online ensemble and cross-fidelity residual surrogates for V5 NAS."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import KFold


def _make_tree_ensemble(
    model_type: str,
    n_estimators: int,
    min_samples_leaf: int,
    random_state: int,
):
    if model_type == "et":
        return ExtraTreesRegressor(
            n_estimators=int(n_estimators),
            min_samples_leaf=int(min_samples_leaf),
            n_jobs=1,
            random_state=int(random_state),
        )
    if model_type == "rf":
        return RandomForestRegressor(
            n_estimators=int(n_estimators),
            min_samples_leaf=int(min_samples_leaf),
            n_jobs=1,
            random_state=int(random_state),
        )
    raise ValueError(f"Unsupported surrogate model_type: {model_type!r}")


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return -1.0
    rho = spearmanr(a, b)[0]
    return float(rho) if np.isfinite(rho) else -1.0


class OnlineEnsembleSurrogate:
    """Online RF/ExtraTrees surrogate predicting scalar validation accuracy + tree std."""

    def __init__(
        self,
        model_type: str = "et",
        n_estimators: int = 100,
        min_samples_leaf: int = 2,
        random_state: int = 0,
    ) -> None:
        self.model_type = model_type
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.random_state = int(random_state)
        self.model = None

    @property
    def is_fitted(self) -> bool:
        return self.model is not None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OnlineEnsembleSurrogate":
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or len(X_arr) != len(y_arr):
            raise ValueError("X must be 2D and match length of y")
        if len(X_arr) == 0:
            raise ValueError("Cannot fit OnlineEnsembleSurrogate on empty data")
        mdl = _make_tree_ensemble(
            self.model_type,
            self.n_estimators,
            self.min_samples_leaf,
            self.random_state,
        )
        mdl.fit(X_arr, y_arr)
        self.model = mdl
        return self

    def predict_with_uncertainty(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Surrogate must be fitted before prediction")
        X_arr = np.asarray(X, dtype=np.float32)
        preds = np.stack([est.predict(X_arr) for est in self.model.estimators_], axis=0)
        return preds.mean(axis=0), preds.std(axis=0)

    def score_ucb(
        self,
        X: np.ndarray,
        beta: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu, std = self.predict_with_uncertainty(X)
        return mu, std, mu + float(beta) * std


class CrossFidelityResidualSurrogate:
    """RF residual surrogate `(struct, val_obs_low) -> delta` with 5-fold OOF Spearman gate."""

    def __init__(
        self,
        model_type: str = "rf",
        n_estimators: int = 100,
        min_samples_leaf: int = 2,
        n_min_cf: int = 16,
        oof_folds: int = 5,
        random_state: int = 0,
    ) -> None:
        self.model_type = model_type
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.n_min_cf = int(n_min_cf)
        self.oof_folds = int(oof_folds)
        self.random_state = int(random_state)
        self.model = None
        self.cf_active: bool = False
        self.last_oof_rho_cf: Optional[float] = None
        self.last_oof_rho_low: Optional[float] = None

    def fit(
        self,
        X_struct: np.ndarray,
        val_obs_low: np.ndarray,
        val_obs_high: np.ndarray,
    ) -> "CrossFidelityResidualSurrogate":
        X_s = np.asarray(X_struct, dtype=np.float32)
        v_low = np.asarray(val_obs_low, dtype=np.float64)
        v_high = np.asarray(val_obs_high, dtype=np.float64)
        n = len(v_high)
        if X_s.ndim != 2 or len(X_s) != n or len(v_low) != n:
            raise ValueError("Mismatched input lengths for CrossFidelityResidualSurrogate")

        self.model = None
        self.cf_active = False
        self.last_oof_rho_cf = None
        self.last_oof_rho_low = None

        if n < self.n_min_cf or n < self.oof_folds:
            return self

        X_cf = np.column_stack([X_s, v_low.astype(np.float32)])
        delta = v_high - v_low
        kf = KFold(n_splits=self.oof_folds, shuffle=True, random_state=self.random_state)
        oof_pred_high = np.zeros(n, dtype=np.float64)
        for tr_idx, va_idx in kf.split(X_cf):
            fold_mdl = _make_tree_ensemble(
                self.model_type,
                self.n_estimators,
                self.min_samples_leaf,
                self.random_state,
            )
            fold_mdl.fit(X_cf[tr_idx], delta[tr_idx])
            oof_pred_high[va_idx] = v_low[va_idx] + fold_mdl.predict(X_cf[va_idx])

        rho_cf = _safe_spearman(oof_pred_high, v_high)
        rho_low = _safe_spearman(v_low, v_high)
        self.last_oof_rho_cf = rho_cf
        self.last_oof_rho_low = rho_low

        if rho_cf > rho_low:
            full_mdl = _make_tree_ensemble(
                self.model_type,
                self.n_estimators,
                self.min_samples_leaf,
                self.random_state,
            )
            full_mdl.fit(X_cf, delta)
            self.model = full_mdl
            self.cf_active = True
        return self

    def score_candidates(
        self,
        X_struct: np.ndarray,
        val_obs_low: np.ndarray,
        beta: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        v_low = np.asarray(val_obs_low, dtype=np.float64)
        if not self.cf_active or self.model is None:
            zeros = np.zeros_like(v_low)
            return v_low.copy(), zeros, v_low.copy(), False
        X_s = np.asarray(X_struct, dtype=np.float32)
        X_cand = np.column_stack([X_s, v_low.astype(np.float32)])
        preds_delta = np.stack([est.predict(X_cand) for est in self.model.estimators_], axis=0)
        preds_high = v_low[None, :] + preds_delta
        mu = preds_high.mean(axis=0)
        std = preds_high.std(axis=0)
        ucb = mu + float(beta) * std
        return mu, std, ucb, True
