"""Built-in repairs: column statistic, similar tuples, regression, dependencies or groups of related tuples."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge


def _mode(values):
    vals, counts = np.unique(values, return_counts=True)
    return vals[counts.argmax()]


def mixed_neighbors(query, reference, cat_cols, count):
    """Exact nearest reference tuples; ties go to the smaller row index.

    The distance is the mean squared difference of the numeric columns plus the share of
    differing categorical columns. Repeated tuples are searched once.
    """
    cats = sorted(cat_cols)
    nums = [j for j in range(query.shape[1]) if j not in cat_cols]
    Q, inverse = np.unique(query, axis=0, return_inverse=True)
    R, group = np.unique(reference, axis=0, return_inverse=True)
    inverse, group = inverse.ravel(), group.ravel()
    members = np.argsort(group, kind='stable')
    start = np.searchsorted(group[members], np.arange(len(R) + 1))
    indices, distances = np.empty((len(Q), count), int), np.empty((len(Q), count))

    def finish(i, near):
        d = np.zeros((1, len(near)))
        if nums:
            d += cdist(Q[i:i + 1, nums], R[near][:, nums], metric='sqeuclidean') / len(nums)
        if cats:
            d += cdist(Q[i:i + 1, cats], R[near][:, cats], metric='hamming')
        rows = [members[start[g]:min(start[g] + count, start[g + 1])] for g in near]
        d = np.repeat(d[0], [len(r) for r in rows])
        rows = np.concatenate(rows)
        best = np.lexsort((rows, d))[:count]
        indices[i], distances[i] = rows[best], d[best]

    k = min(count, len(R))
    if not cats and len(nums) <= 8:
        tree = cKDTree(R)
        for s in range(0, len(Q), 20000):
            radius = tree.query(Q[s:s + 20000], k=[k])[0][:, 0]
            for i, near in enumerate(tree.query_ball_point(Q[s:s + 20000], radius * (1. + 1e-9) + 1e-12), s):
                finish(i, np.array(near))
        return indices[inverse], distances[inverse]

    A, B = Q[:, nums] / np.sqrt(max(1, len(nums))), R[:, nums] / np.sqrt(max(1, len(nums)))
    a, b = (A ** 2).sum(axis=1), (B ** 2).sum(axis=1)
    slack = 1e-10 * (1. + a + b.max())
    A *= -2.
    sample = np.random.RandomState(0).permutation(len(R))[:max(k, 20000)]
    size = max(1, int(1e8 / len(R)))

    def shifted(rows, columns):
        """Approximate distances without the term that is constant for a query."""
        D = A[rows] @ B[columns].T
        D += b[columns]
        if cats:
            D += cdist(Q[rows][:, cats], R[columns][:, cats], metric='hamming')
        return D

    for s in range(0, len(Q), size):
        rows = np.arange(s, min(s + size, len(Q)))
        bound = np.partition(shifted(rows, sample), k - 1, axis=1)[:, k - 1] + 2. * slack[rows]
        hit, near = np.nonzero(shifted(rows, slice(None)) <= bound[:, None])
        for i, columns in zip(rows, np.split(near, np.searchsorted(hit, np.arange(1, len(rows))))):
            finish(i, columns)
    return indices[inverse], distances[inverse]


class BuiltInRepairs:
    """Repairs of the detected defects.

    Every attribute is learned from the tuples in which it has no detected defect. Defects in their other attributes are
    filled with the column statistic. Regression estimates stay within the range of the values they are learned from.
    """

    def __init__(self, n_neighbors=5, max_reg_cols=24):
        self.n_neighbors, self.max_reg_cols = n_neighbors, max_reg_cols

    def fit(self, X, defects, cat_cols=()):
        self.X, self.ok, self.cats = X, defects == 0, set(cat_cols)
        n, d = X.shape
        self.statistics, self.low, self.high = np.zeros(d), np.zeros(d), np.zeros(d)
        for j in range(d):
            values = X[self.ok[:, j], j] if self.ok[:, j].any() else X[:, j]
            self.statistics[j] = _mode(values) if j in self.cats else np.median(values)
            self.low[j], self.high[j] = values.min(), values.max()
        self.filled = np.where(self.ok, X, self.statistics)
        return self

    def neighbor_estimates(self, rows):
        """Weighted mean, or most frequent value, of those of the nearest tuples whose value has no detected defect; the statistic if there is none."""
        out = np.repeat(self.statistics[None], len(rows), axis=0)
        near, distances = mixed_neighbors(self.filled[rows], self.filled, self.cats, min(self.n_neighbors + 1, len(self.X)))  # a tuple is among its own neighbors
        for s in range(0, len(rows), 20000):
            donors, valid = near[s:s + 20000], self.ok[near[s:s + 20000]]
            weights = valid / np.maximum(distances[s:s + 20000], 1e-8)[:, :, None]
            total = weights.sum(axis=1)
            mean = (self.X[donors] * weights).sum(axis=1) / np.where(total > 0, total, 1.)
            out[s:s + 20000] = np.where(total > 0, mean, self.statistics)
            for j in self.cats:
                out[s:s + 20000, j] = [_mode(v[m]) if m.any() else self.statistics[j] for v, m in zip(self.X[donors, j], valid[:, :, j])]
        return out

    def design(self, j):
        """The other attributes as regression input. Categorical ones are one-hot encoded."""
        parts = [(self.filled[:, c, None] == np.unique(self.filled[:, c])).astype(float) if c in self.cats else self.filled[:, c, None] for c in range(self.X.shape[1]) if c != j]
        return np.hstack(parts)

    def generate(self, rows, rule_spec=None, detector=None):
        """Original tuple and four repairs for each of the given tuples."""
        X, d = self.X, self.X.shape[1]
        base, flags, stat = X[rows].copy(), ~self.ok[rows], self.filled[rows]
        knn, reg, fd = base.copy(), base.copy(), base.copy()
        if len(rows):
            estimates = self.neighbor_estimates(rows)
            knn = np.where(flags, estimates, base)
            active = np.flatnonzero(flags.any(axis=0))
            for j in active[np.argsort(-flags[:, active].sum(axis=0), kind='stable')[:self.max_reg_cols]]:
                known = self.ok[:, j]
                if j in self.cats:
                    prediction = estimates[:, j]
                elif d > 1 and known.any():
                    A = self.design(j)
                    prediction = np.clip(Ridge(alpha=1.).fit(A[known], X[known, j]).predict(A[rows]), self.low[j], self.high[j])
                else:
                    prediction = stat[:, j]
                reg[flags[:, j], j] = prediction[flags[:, j]]
        if rule_spec is not None and rule_spec.fds:
            for lhs, rhs, table in detector.fd_tables_:
                for i, row in enumerate(base):
                    value = table.get(tuple(row[list(lhs)]))
                    if value is not None:
                        fd[i, rhs] = value
        elif len(rows) and d >= 2:
            anchor = int(np.argmin((~self.ok).sum(axis=0)))
            known = self.ok[:, anchor]
            bins = np.unique(np.percentile(X[known, anchor] if known.any() else X[:, anchor], np.arange(10, 100, 10)))
            group, own = np.digitize(self.filled[:, anchor], bins), np.digitize(stat[:, anchor], bins)
            for b in np.unique(own):
                members, vec = group == b, self.statistics.copy()
                for j in range(d):
                    values = X[members & self.ok[:, j], j]
                    if len(values):
                        vec[j] = _mode(values) if j in self.cats else np.median(values)
                fd[own == b] = np.where(flags[own == b], vec, base[own == b])
        return np.stack([base, stat, knn, reg, fd], axis=1)

    def conditional(self, rows, y, trusted, min_tuples=20):
        """Regression repair from the remaining attributes and the label."""
        out, flags = self.X[rows].copy(), ~self.ok[rows]
        A = np.column_stack((self.filled, np.where(np.isfinite(y), y, np.mean(y[np.isfinite(y)]))))
        for j in np.argsort(-flags.sum(axis=0), kind='stable')[:self.max_reg_cols]:
            known = self.ok[:, j] & trusted
            if j in self.cats or not flags[:, j].any() or known.sum() < min_tuples:
                continue
            keep = np.arange(A.shape[1]) != j
            B = A[known][:, keep]
            mean, scale = B.mean(axis=0), B.std(axis=0)
            scale = np.where(scale > 1e-9, scale, 1.)
            model = Ridge(alpha=1.).fit((B - mean) / scale, self.X[known, j])
            prediction = np.clip(model.predict((A[rows][:, keep] - mean) / scale), self.low[j], self.high[j])
            out[flags[:, j], j] = prediction[flags[:, j]]
        return out
