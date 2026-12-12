"""Influence of a candidate repair, computed in the representation of the downstream model."""
import copy
from typing import Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import expit, softmax, logsumexp
from scipy.sparse.linalg import LinearOperator, cg
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, LinearSVC, LinearSVR

SUPPORTED_MODELS = ("svm", "lr", "gbdt", "mlp")


class LinearInfluence:
    """Mean data loss + ||w||²/(2 n C), with an unpenalized intercept.

    LR uses binary logistic / multiclass softmax; SVM uses half squared hinge
    (one versus rest); regression uses half squared / squared epsilon loss.
    """
    def __init__(self, task="classification", family="lr", C=1., damping=1e-2,
                 cg_threshold=256, epsilon=.1):
        self.task, self.family, self.C = task, family, C
        self.damping, self.cg_threshold, self.epsilon = damping, cg_threshold, epsilon

    def _design(self, X):
        return np.column_stack((np.asarray(X, float), np.ones(len(X))))

    def get_params(self, deep=True):
        return {name: getattr(self, name) for name in
                ('task', 'family', 'C', 'damping', 'cg_threshold', 'epsilon')}

    def _targets(self, y):
        y = np.asarray(y)
        if self.task == "regression":
            return y[:, None]
        if self.outputs_ == 1:
            return (y == self.classes_[-1]).astype(float)[:, None]
        return (y[:, None] == self.classes_[None, :]).astype(float)

    def _terms(self, A, y, theta):
        s = A @ theta.reshape(self.outputs_, -1).T
        target = self._targets(y)
        if self.task == "classification" and self.family == "lr":
            if self.outputs_ == 1:
                p = expit(s)
                loss = (np.logaddexp(0., s) - target * s).sum(axis=1)
                return loss, p - target, p * (1. - p)
            p = softmax(s, axis=1)
            loss = logsumexp(s, axis=1) - (target * s).sum(axis=1)
            return loss, p - target, p
        if self.task == "classification":
            sign = 2. * target - 1.
            residual = np.maximum(0., 1. - sign * s)
            return .5 * (residual ** 2).sum(axis=1), -sign * residual, (residual > 0).astype(float)
        residual = s - target
        if self.family == "svm":
            active = np.maximum(0., np.abs(residual) - self.epsilon)
            return .5 * (active ** 2).ravel(), np.sign(residual) * active, (active > 0).astype(float)
        return .5 * (residual ** 2).ravel(), residual, np.ones_like(residual)

    def fit(self, X, y):
        self.X_, self.y_ = np.asarray(X, float), np.asarray(y)
        self.n_ = len(X)
        self.classes_ = np.unique(y) if self.task == "classification" else None
        self.outputs_ = max(1, len(self.classes_) if len(self.classes_) > 2 else 1) if self.classes_ is not None else 1
        self.A_ = self._design(X)
        self.reg_ = np.tile(np.r_[np.full(self.A_.shape[1] - 1, 1. / (self.n_ * self.C)), 0.], self.outputs_)
        p = len(self.reg_)
        def objective(theta):
            loss, derivative, _ = self._terms(self.A_, y, theta)
            gradient = (derivative.T @ self.A_ / self.n_).ravel() + self.reg_ * theta
            return float(loss.mean() + .5 * np.dot(self.reg_, theta ** 2)), gradient
        if self.task == "regression" and self.family == "lr":
            H = self.A_.T @ self.A_ / self.n_ + np.diag(self.reg_)
            self.theta_ = np.linalg.solve(H, self.A_.T @ y / self.n_)
        else:
            result = minimize(objective, np.zeros(p), jac=True, method="L-BFGS-B",
                              options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-8})
            self.theta_ = result.x
            self.optimization_ = result
        _, _, curvature = self._terms(self.A_, y, self.theta_)
        self.curvature_ = curvature
        if self.task == "classification" and self.family == "lr" and self.outputs_ > 1:
            trace_factor = (curvature * (1. - curvature)).sum(axis=1)
        else:
            trace_factor = curvature.sum(axis=1)
        trace = np.dot(trace_factor, (self.A_ ** 2).sum(axis=1)) / self.n_ + self.reg_.sum()
        self.damping_ = self.damping * trace / p
        self.operator_ = LinearOperator((p, p), matvec=self._hvp, dtype=float)
        self.factor_ = None
        if p <= self.cg_threshold:
            H = np.column_stack([self._hvp(e) for e in np.eye(p)])
            self.factor_ = cho_factor(H)
        return self

    def _hvp(self, vector):
        V = vector.reshape(self.outputs_, -1)
        projection = self.A_ @ V.T
        if self.task == "classification" and self.family == "lr" and self.outputs_ > 1:
            p = self.curvature_
            weighted = p * (projection - (p * projection).sum(axis=1, keepdims=True))
        else:
            weighted = self.curvature_ * projection
        return (weighted.T @ self.A_ / self.n_).ravel() + (self.reg_ + self.damping_) * vector

    def solve(self, rhs):
        rhs = np.asarray(rhs, float)
        if self.factor_ is not None:
            return cho_solve(self.factor_, rhs)
        if rhs.ndim == 2:
            return np.column_stack([self.solve(b) for b in rhs.T])
        result, info = cg(self.operator_, rhs, rtol=1e-9, atol=0., maxiter=10 * len(rhs))
        if info != 0:
            raise RuntimeError("Influence conjugate gradient did not converge: info=%s" % info)
        return result

    def gradients(self, X, y):
        A = self._design(X)
        _, derivative, _ = self._terms(A, y, self.theta_)
        return (derivative[:, :, None] * A[:, None, :]).reshape(len(A), -1)

    def loss(self, X, y):
        return self._terms(self._design(X), y, self.theta_)[0]

    def predict_proba(self, X):
        scores = self._design(X) @ self.theta_.reshape(self.outputs_, -1).T
        if len(self.classes_) == 1:
            return np.ones((len(X), 1))
        if self.outputs_ == 1:
            p = expit(scores.ravel())
            return np.column_stack((1. - p, p))
        return softmax(scores, axis=1)

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_proba(X).argmax(axis=1)]
        return self._design(X) @ self.theta_


class Standardizer:
    """Feature scale that extreme outliers of the input table do not inflate.

    A column is divided by its standard deviation in the fitted table. The deviation is bounded by the deviations of
    the same input column with and without extreme outliers, so a nearly constant column does not blow up. A column
    that is constant in the input table, for example because its values could not be parsed, has no such bounds.
    """
    def __init__(self, reference, fence=10.):
        X = np.asarray(reference, float)
        low, high = np.percentile(X, [25, 75], axis=0)
        inside = (X >= low - fence * (high - low)) & (X <= high + fence * (high - low)) | (high <= low)
        self.mean0_, self.upper_ = X.mean(axis=0), X.std(axis=0)
        self.lower_ = np.minimum(np.nanstd(np.where(inside, X, np.nan), axis=0), self.upper_)
        self.lower_ = np.where(self.lower_ > 0, self.lower_, self.upper_)
        self.constant_ = self.upper_ <= 1e-13 * np.maximum(1., np.abs(self.mean0_))
        self.adaptive_ = self.constant_ | (self.lower_ < (1. - 1e-9) * self.upper_)

    def fit(self, X):
        mean, std = X.mean(axis=0), X.std(axis=0)
        free = np.where(std > 1e-13 * np.maximum(1., np.abs(mean)), std, 1.)
        self.mean_ = np.where(self.adaptive_, mean, self.mean0_)
        self.std_ = np.where(self.constant_, free, np.where(self.adaptive_, np.clip(std, self.lower_, self.upper_), self.upper_))
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


class ModelAdapter:
    """Downstream model M and the linear head used to estimate influence.

    The head is fitted on the representation phi_M(x): the input features for SVM and LR,
    the per-tree outputs for GBDT, and the last hidden layer for MLP. A scaler, if given, is
    fitted on the training table of every model except GBDT, which does not depend on the scale.
    """
    max_dim = 128
    svm_max_iter = 1000000

    def __init__(self, task="classification", model_family="svm", C=1., random_state=42,
                 damping=1e-2, cg_threshold=256, scaler=None, table_size=None, table_classes=None):
        self.task, self.model_family, self.C = task, model_family, float(C)
        self.scaler_ = copy.copy(scaler) if model_family != "gbdt" else None
        self.random_state, self.damping, self.cg_threshold = random_state, damping, cg_threshold
        self.table_size = table_size  # tuples of the input table; it fixes the configuration, whatever a method deletes
        self.table_classes = table_classes  # classes of the validation labels, as for the reported scores
        self.model_, self.classes_, self.head_ = None, None, None

    def _holdout_ok(self, y):
        """Early stopping holds out a tenth of the tuples, stratified by class, so it needs two tuples of every class."""
        if self.task != "classification" or y is None:
            return True
        counts = np.unique(y, return_counts=True)[1]
        return counts.min() >= 2 and np.ceil(.1 * len(y)) >= len(counts)

    def _build_estimator(self, n_samples: int, n_classes: int = 2, n_features: int = 10, y=None):
        """n_samples and n_classes describe the input table, so the configuration does not depend on the tuples a method deletes."""
        if self.model_family == "svm":
            if self.task == "classification":
                # large tables or many classes
                if n_samples > 12000 or n_classes > 15:
                    return LinearSVC(
                        C=self.C,
                        dual=(n_samples <= n_features),
                        max_iter=3000,
                        random_state=self.random_state,
                    )
                return SVC(kernel="linear", C=self.C, max_iter=self.svm_max_iter, random_state=self.random_state)
            else:
                return LinearSVR(C=self.C, epsilon=.1, max_iter=100000, random_state=self.random_state)

        if self.model_family == "lr":
            if self.task == "classification":
                return LogisticRegression(C=self.C, max_iter=3000, random_state=self.random_state)
            return Ridge(alpha=1.0 / max(self.C, 1e-4), random_state=self.random_state)

        if self.model_family == "gbdt":
            stop = n_samples > 10000 and self._holdout_ok(y)
            if self.task == "classification":
                if n_classes > 15:
                    return HistGradientBoostingClassifier(max_iter=35, early_stopping=stop, random_state=self.random_state)
                if n_samples > 15000 or n_classes > 10:
                    return HistGradientBoostingClassifier(max_iter=80, early_stopping=stop, random_state=self.random_state)
                return GradientBoostingClassifier(n_estimators=80, random_state=self.random_state)
            else:
                if n_samples > 15000:
                    return HistGradientBoostingRegressor(max_iter=80, early_stopping=stop, random_state=self.random_state)
                return GradientBoostingRegressor(n_estimators=80, random_state=self.random_state)

        # mlp: early stopping on larger tables, if every class can be part of the hold-out
        stop = n_samples > 2000 and self._holdout_ok(y)
        if self.task == "classification":
            return MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=200,
                early_stopping=stop,
                random_state=self.random_state,
            )
        return MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=200,
            early_stopping=stop,
            random_state=self.random_state,
        )

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.classes_ = np.unique(y) if self.task == "classification" else None
        n_classes = len(self.classes_) if self.classes_ is not None else 1
        if self.scaler_ is not None:
            X = self.scaler_.fit(X).transform(X)
        self.model_ = self._build_estimator(self.table_size or len(X), self.table_classes or n_classes, X.shape[1], y)
        self.model_.fit(X, y.astype(int) if self.task == "classification" else y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return self.model_.predict(X if self.scaler_ is None else self.scaler_.transform(X))

    def fit_head(self, X, y):
        """Fit the linear head on phi_M of the labeled training tuples. phi_M of a linear model is the input itself."""
        if self.model_family in ("gbdt", "mlp"):
            self.fit(X, y)
        elif self.scaler_ is not None:
            self.scaler_.fit(np.asarray(X, float))
        Z = self._raw_representation(X)
        self.shift_, self.spread_, self.projection_ = 0., 1., None
        if self.model_family in ("gbdt", "mlp"):
            if Z.shape[1] > self.max_dim:
                rng = np.random.RandomState(0)
                self.projection_ = rng.normal(0., 1. / np.sqrt(self.max_dim), (Z.shape[1], self.max_dim))
                Z = Z @ self.projection_
            self.shift_, self.spread_ = Z.mean(axis=0), Z.std(axis=0)
            self.spread_ = np.where(self.spread_ > 1e-9, self.spread_, 1.)
            Z = (Z - self.shift_) / self.spread_
        family = "svm" if self.model_family == "svm" else "lr"
        self.head_ = LinearInfluence(self.task, family, self.C, self.damping, self.cg_threshold).fit(Z, y)
        return self

    def _raw_representation(self, X):
        X = np.asarray(X, float)
        if self.scaler_ is not None:
            X = self.scaler_.transform(X)
        if self.model_family in ("svm", "lr"):
            return X
        if self.model_family == "mlp":
            H = X
            for W, b in zip(self.model_.coefs_[:-1], self.model_.intercepts_[:-1]):
                H = np.maximum(0., H @ W + b)
            return H
        stages = self.model_.staged_decision_function(X) if self.task == "classification" else self.model_.staged_predict(X)
        S = np.stack([np.asarray(s).reshape(len(X), -1) for s in stages], axis=1)
        return np.diff(S, axis=1, prepend=0.).reshape(len(X), -1)

    def represent(self, X):
        Z = self._raw_representation(X)
        if self.projection_ is not None:
            Z = Z @ self.projection_
        return (Z - self.shift_) / self.spread_

    def set_evaluation(self, X, y):
        """v = (H + damping I)^{-1} g_V."""
        known = np.isin(y, self.head_.classes_) if self.task == "classification" else np.ones(len(y), bool)
        self.v_ = self.head_.solve(self.head_.gradients(self.represent(X[known]), y[known]).mean(axis=0))
        return self

    def influence_projection(self, X, y):
        """v' grad l(z) / n for every tuple; an unlabeled tuple contributes no loss."""
        out = np.zeros(len(X))
        V = self.v_.reshape(self.head_.outputs_, -1)
        valid = np.flatnonzero(np.isfinite(y))
        if self.task == "classification":
            valid = valid[np.isin(y[valid], self.head_.classes_)]
        for start in range(0, len(valid), 20000):
            rows = valid[start:start + 20000]
            A = self.head_._design(self.represent(X[rows]))
            _, derivative, _ = self.head_._terms(A, y[rows], self.head_.theta_)
            out[rows] = (derivative * (A @ V.T)).sum(axis=1)
        return out / self.head_.n_

    def sample_importance(self, X, y):
        """iota_i = ||(H + damping I)^{-1} grad l_i||; gradients have rank-one form per output."""
        out = np.zeros(len(X))
        valid = np.flatnonzero(np.isfinite(y))
        if self.head_.factor_ is None:
            # Wide heads: the damped diagonal replaces the full inverse.
            diag = np.array([1.])
        for start in range(0, len(valid), 512):
            rows = valid[start:start + 512]
            grad = self.head_.gradients(self.represent(X[rows]), y[rows])
            if self.head_.factor_ is not None:
                out[rows] = np.linalg.norm(cho_solve(self.head_.factor_, grad.T), axis=0)
            else:
                if len(diag) == 1:
                    h = self.head_
                    curvature = h.curvature_ * (1. - h.curvature_) if h.task == "classification" and h.family == "lr" and h.outputs_ > 1 else h.curvature_
                    diag = (curvature.T @ h.A_ ** 2 / h.n_).ravel() + h.reg_ + h.damping_
                out[rows] = np.linalg.norm(grad / diag, axis=1)
        return out
