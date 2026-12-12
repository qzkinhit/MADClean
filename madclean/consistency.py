"""The consistency score is the squared Mahalanobis distance of a tuple to the Gaussian component of a Gaussian-uniform mixture.
The mixture is fitted per class in classification and to the features and target jointly in regression.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np


@dataclass
class ComponentParams:
    mean: np.ndarray
    cov: np.ndarray          # Full covariance (d, d) when d <= max_rank
    tau: float
    box_min: np.ndarray
    box_max: np.ndarray
    log_uniform_density: float
    # Subspace-shrinkage representation for fast & exact SPD evaluation in any dimension d:
    # Sigma = U @ diag(eigvals_sub - sigma_perp_sq) @ U.T + sigma_perp_sq * I_d
    eigvecs: np.ndarray      # (d, r)
    eigvals: np.ndarray      # (r,) strictly >= sigma_perp_sq > 0
    sigma_perp_sq: float     # > 0
    log_det: float           # exact log|Sigma| > -inf


class ConsistencyScore:
    """Fit a Gaussian-uniform mixture and score tuples by squared Mahalanobis distance."""

    def __init__(
        self,
        task: str = "classification",
        reg_lambda: float = 1e-2,
        max_rank: int = 32,
        max_iters: int = 40,
        tol: float = 1e-4,
        init_tau: float = 0.8,
    ):
        if task not in ("classification", "regression"):
            raise ValueError(f"Unsupported task: {task}")
        self.task = task
        self.reg_lambda = float(max(reg_lambda, 1e-5))
        self.max_rank = int(max(1, max_rank))
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.init_tau = float(np.clip(init_tau, 0.1, 0.95))
        self.components_: Dict[int, ComponentParams] = {}
        self.y_scale_: Tuple[float, float] = (0.0, 1.0)

    def _prepare_joint(self, X: np.ndarray, y: Optional[np.ndarray]) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if getattr(self, "x_med_", None) is not None and getattr(self, "x_scale_", None) is not None:
            X = (X - self.x_med_[None, :]) / self.x_scale_[None, :]
        if self.task == "regression" and y is not None:
            yv = np.nan_to_num(np.asarray(y, dtype=np.float64).reshape(-1), nan=self.y_scale_[0])
            ym, ys = self.y_scale_
            ys = max(ys, 1e-8)
            yz = ((yv - ym) / ys).reshape(-1, 1)
            return np.hstack([X, yz])
        return X

    @staticmethod
    def _build_spd_params(
        mean: np.ndarray,
        centered: np.ndarray,
        weights: np.ndarray,
        tau: float,
        box_min: np.ndarray,
        box_max: np.ndarray,
        reg_lambda: float,
        max_rank: int,
    ) -> ComponentParams:
        n, d = centered.shape
        w_sum = max(float(np.sum(weights)), 1e-8)
        sqrt_w = np.sqrt(weights / w_sum)[:, None]
        Z = centered * sqrt_w  # (n, d), empirical cov is Z.T @ Z

        r = min(d, max_rank, max(1, n))
        if d <= max_rank:
            cov_emp = Z.T @ Z
            cov_emp = 0.5 * (cov_emp + cov_emp.T)
            evals, evecs = np.linalg.eigh(cov_emp)
            order = np.argsort(evals)[::-1]
            evals = np.maximum(evals[order], 0.0) + reg_lambda
            evecs = evecs[:, order]
            sigma_perp_sq = reg_lambda
            cov_full = evecs @ (evals[:, None] * evecs.T)
            cov_full = 0.5 * (cov_full + cov_full.T)
            log_det = float(np.sum(np.log(evals)))
        else:
            # Keep at most max_rank singular directions for wide tables.
            _, svals, vt = np.linalg.svd(Z, full_matrices=False)
            r_eff = min(r, len(svals))
            top_var = (svals[:r_eff] ** 2)
            rem_trace = float(np.sum(svals[r_eff:] ** 2)) if len(svals) > r_eff else 0.0
            sigma_perp_sq = reg_lambda + rem_trace / max(1, d - r_eff)
            evals = top_var + sigma_perp_sq
            evecs = vt[:r_eff].T  # (d, r_eff)
            cov_full = np.empty((0, 0), dtype=np.float64)
            log_det = float(np.sum(np.log(evals)) + (d - r_eff) * np.log(sigma_perp_sq))

        spans = np.maximum(box_max - box_min, 1e-3)
        log_u = -float(np.sum(np.log(spans)))

        return ComponentParams(
            mean=mean.copy(),
            cov=cov_full,
            tau=float(np.clip(tau, 0.05, 0.995)),
            box_min=box_min.copy(),
            box_max=box_max.copy(),
            log_uniform_density=log_u,
            eigvecs=evecs,
            eigvals=evals,
            sigma_perp_sq=float(sigma_perp_sq),
            log_det=log_det,
        )

    @staticmethod
    def _mahalanobis_sq(Z: np.ndarray, comp: ComponentParams) -> np.ndarray:
        diff = Z - comp.mean[None, :]
        d = diff.shape[1]
        r = comp.eigvecs.shape[1]
        proj = diff @ comp.eigvecs  # (n, r)
        if r == d:
            maha = np.sum((proj ** 2) / comp.eigvals[None, :], axis=1)
        else:
            norm_sq = np.sum(diff ** 2, axis=1)
            proj_norm_sq = np.sum(proj ** 2, axis=1)
            perp_sq = np.maximum(0.0, norm_sq - proj_norm_sq)
            maha = (
                np.sum((proj ** 2) / comp.eigvals[None, :], axis=1)
                + perp_sq / comp.sigma_perp_sq
            )
        return np.maximum(0.0, maha)

    @classmethod
    def _log_gaussian(cls, Z: np.ndarray, comp: ComponentParams) -> np.ndarray:
        d = Z.shape[1]
        maha = cls._mahalanobis_sq(Z, comp)
        return -0.5 * (d * np.log(2.0 * np.pi) + comp.log_det + maha)

    def _fit_single_component(self, Z: np.ndarray) -> Tuple[ComponentParams, np.ndarray]:
        n, d = Z.shape
        # Robust initialization using coordinate-wise median and IQR to avoid outlier capture
        med = np.median(Z, axis=0)
        q25, q75 = np.percentile(Z, [25, 75], axis=0)
        iqr_std = np.maximum((q75 - q25) / 1.349, 0.1)
        z_rob = np.mean(((Z - med) / iqr_std) ** 2, axis=1)
        inlier_mask = (z_rob <= 9.0) & (z_rob <= np.quantile(z_rob, 0.80))
        if np.sum(inlier_mask) < 2:
            inlier_mask = np.argsort(z_rob) < min(n, max(2, int(0.67 * n)))

        weights = inlier_mask.astype(np.float64)
        mean = np.average(Z, axis=0, weights=weights)
        margin = 0.05 * np.maximum(np.ptp(Z, axis=0), 1.0)
        box_min = np.min(Z, axis=0) - margin
        box_max = np.max(Z, axis=0) + margin
        tau = self.init_tau

        comp = self._build_spd_params(
            mean, Z - mean, weights, tau, box_min, box_max, self.reg_lambda, self.max_rank
        )
        gamma = weights.copy()

        for _ in range(self.max_iters):
            # E-step: exact log-sum-exp posterior responsibility under Gaussian + Uniform mixture
            log_g = np.log(comp.tau) + self._log_gaussian(Z, comp)
            log_u = np.log(1.0 - comp.tau) + comp.log_uniform_density
            m_max = np.maximum(log_g, log_u)
            log_denom = m_max + np.log(np.exp(log_g - m_max) + np.exp(log_u - m_max))
            gamma_new = np.clip(np.exp(log_g - log_denom), 1e-6, 1.0 - 1e-6)

            # M-step
            w_sum = float(np.sum(gamma_new))
            new_tau = float(np.clip(w_sum / max(1, n), 0.1, 0.995))
            new_mean = np.sum(gamma_new[:, None] * Z, axis=0) / max(w_sum, 1e-8)
            new_comp = self._build_spd_params(
                new_mean,
                Z - new_mean,
                gamma_new,
                new_tau,
                box_min,
                box_max,
                self.reg_lambda,
                self.max_rank,
            )
            shift = float(np.max(np.abs(new_mean - comp.mean)))
            comp = new_comp
            gamma = gamma_new
            if shift < self.tol:
                break

        return comp, gamma

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConsistencyScore":
        X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.asarray(y).copy()
        self.components_.clear()
        self.responsibilities_ = np.ones(len(X), dtype=np.float64)
        self.x_med_ = None
        self.x_scale_ = None
        if len(X) >= 20:
            self.x_med_ = np.median(X, axis=0)
            q25, q75 = np.percentile(X, [25, 75], axis=0)
            iqr_s = (q75 - q25) / 1.349
            # Use a percentile range for continuous columns with a small IQR and a large outlier.
            is_cont = np.array([len(np.unique(X[:, j])) > 5 for j in range(X.shape[1])], dtype=bool)
            max_abs = np.max(np.abs(X - self.x_med_[None, :]), axis=0)
            lo_q, hi_q = np.percentile(X, [5, 95], axis=0)
            squashed_s = np.maximum((hi_q - lo_q) / 3.29, 1e-4)
            use_squashed = is_cont & (iqr_s <= 1e-3) & (max_abs > 25.0)
            safe_fallback = np.where(use_squashed, squashed_s, np.maximum(np.std(X, axis=0), 1.0))
            self.x_scale_ = np.where(is_cont & (iqr_s > 1e-3), iqr_s, safe_fallback)

        if self.task == "regression":
            yf = y.astype(np.float64)
            fin = np.isfinite(yf)
            med_y = float(np.median(yf[fin])) if np.any(fin) else 0.0
            yf[~fin] = med_y
            mad_y = float(np.median(np.abs(yf - med_y)) * 1.4826)
            std_y = mad_y if mad_y > 1e-6 else max(float(np.std(yf)), 1.0)
            self.y_scale_ = (med_y, std_y)
            Z = self._prepare_joint(X, yf)
            comp, gamma = self._fit_single_component(Z)
            self.components_[0] = comp
            self.responsibilities_ = gamma
        else:
            yf = y.astype(np.float64)
            fin = np.isfinite(yf)
            if not np.all(fin):
                vals_f, cnts_f = np.unique(yf[fin], return_counts=True)
                fill_c = vals_f[np.argmax(cnts_f)] if len(vals_f) > 0 else 0.0
                yf[~fin] = fill_c
                y = yf
            classes = np.unique(y)
            X_prep = self._prepare_joint(X, None)
            # Fit global fallback component as well
            global_comp, _ = self._fit_single_component(X_prep)
            self.global_component_ = global_comp
            for idx, c in enumerate(classes):
                mask = (y == c)
                if np.sum(mask) >= 3:
                    comp, gamma_c = self._fit_single_component(X_prep[mask])
                    self.components_[int(idx)] = comp
                    self.responsibilities_[mask] = gamma_c
                else:
                    self.components_[int(idx)] = global_comp
                    self.responsibilities_[mask] = 0.5
            self.class_to_key_ = {c: int(idx) for idx, c in enumerate(classes)}
        return self

    def score_log_density(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Compute log N(z_i | mu_{c_i}, Sigma_{c_i}) per tuple."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if self.task == "regression":
            Z = self._prepare_joint(X, np.asarray(y, dtype=np.float64))
            return self._log_gaussian(Z, self.components_[0])

        X_prep = self._prepare_joint(X, None)
        y_arr = np.asarray(y).reshape(-1)
        scores = np.zeros(len(X_prep), dtype=np.float64)
        for c in np.unique(y_arr):
            mask = (y_arr == c)
            key = self.class_to_key_.get(c, None)
            comp = self.components_[key] if key is not None else self.global_component_
            scores[mask] = self._log_gaussian(X_prep[mask], comp)
        return scores

    def mahalanobis_squared(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Exact squared Mahalanobis distance >= 0."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if self.task == "regression":
            Z = self._prepare_joint(X, np.asarray(y, dtype=np.float64))
            return self._mahalanobis_sq(Z, self.components_[0])

        X_prep = self._prepare_joint(X, None)
        y_arr = np.asarray(y).reshape(-1)
        out = np.zeros(len(X_prep), dtype=np.float64)
        for c in np.unique(y_arr):
            mask = (y_arr == c)
            key = self.class_to_key_.get(c, None)
            comp = self.components_[key] if key is not None else self.global_component_
            out[mask] = self._mahalanobis_sq(X_prep[mask], comp)
        return out
