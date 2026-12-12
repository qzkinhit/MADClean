"""Training-only robust FDR detection and the supplied rule-file grammar."""
from dataclasses import dataclass, field
import re
from typing import Dict, List, Set, Tuple
import numpy as np
from scipy.special import ndtr, ndtri


def _text(value):
    s = str(value).strip()
    try:
        return format(float(s), '.12g')
    except ValueError:
        return s.lower()


@dataclass
class RuleSpec:
    domains: Dict[int, Set[str]] = field(default_factory=dict)
    regexes: Dict[int, str] = field(default_factory=dict)
    fds: List[Tuple[Tuple[int, ...], int]] = field(default_factory=list)
    bounds: dict = field(default_factory=dict)
    invalid_regexes: list = field(default_factory=list)
    cfds: list = field(default_factory=list)
    dcs: list = field(default_factory=list)
    columns: list = field(default_factory=list)

    @classmethod
    def from_file(cls, path, feature_names, label_name=None):
        names = list(feature_names) + ([label_name] if label_name else [])
        index = {name: j for j, name in enumerate(names)}
        spec = cls(columns=names)
        section = ''
        with open(path) as stream:
            for raw in stream:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                if line.startswith('['):
                    section = line
                    continue
                if section == '[DOMAIN]':
                    name, value = line.split(':', 1)
                    if name not in index:
                        continue
                    j = index[name]
                    if 'ENUM' in value:
                        spec.domains[j] = {_text(v) for v in value.split('{')[1].split('}')[0].split(',')}
                    else:
                        kind, lo, hi = re.fullmatch(r'\s*(INT|FLOAT)\s*\[([^,]+),([^]]+)\]', value).groups()
                        spec.bounds[j] = (float(lo), float(hi), kind == 'INT')
                elif section == '[REGEX]':
                    name, pattern = line.split(':', 1)
                    targets = range(len(feature_names)) if name == 'ALL_FEATURES' else [index[name]]
                    spec.invalid_regexes.extend((j, pattern.strip()) for j in targets)
                elif section == '[FD]':
                    lhs, rhs = line.split('=>')
                    lhs_names = [s.strip() for s in lhs.split(',')]
                    if all(s in index for s in lhs_names) and rhs.strip() in index:
                        spec.fds.append((tuple(index[s] for s in lhs_names), index[rhs.strip()]))
                elif section == '[CFD]':
                    m = re.fullmatch(r'(.+?)=(.+?),\s*n_anomaly(<=|>=)(\d+)\s*=>\s*(.+?)\s+(EXCESS|DEFICIT)\s*>=\s*([\d.]+)\s+FROM_BASELINE\s+([\d.]+)', line)
                    if m is None:  # Only the anomaly-count form constrains a feature value.
                        continue
                    label, value, op, count, feature, direction, threshold, baseline = m.groups()
                    spec.cfds.append((index[label], _text(value), op, int(count), index[feature], direction, float(threshold), float(baseline)))
                elif section == '[DC]':
                    # Store parsed predicates; MARK selects the cell to flag.
                    predicates, mark = [], None
                    for token in line.split('&')[1:]:
                        if token.startswith('MARK('):
                            mark = index[token[8:-1]]
                        elif token.startswith('GT(ABS('):
                            m = re.fullmatch(r'GT\(ABS\(t1\.(.+?) - t1\.(.+?)\),\s*([\d.]+)\)', token)
                            a, b, threshold = m.groups()
                            predicates.append(('ABS', index[a], index[b], float(threshold)))
                        else:
                            m = re.fullmatch(r'(NEQ|EQ|GTE|LTE|GT|LT)\(t1\.(.+?),\s*(.+)\)', token)
                            op, name, value = m.groups()
                            predicates.append((op, index[name], value))
                    spec.dcs.append((predicates, mark))
        return spec

    def violations(self, raw, include_fds=True):
        raw = np.asarray(raw, object)
        n, d = raw.shape
        bad = np.zeros((n, d), dtype=float)
        strings = np.vectorize(_text, otypes=[object])(raw)
        def numeric(j):
            values = np.full(n, np.nan)
            for i, v in enumerate(raw[:, j]):
                try:
                    values[i] = float(v)
                except (ValueError, TypeError):
                    pass
            return values
        for j, allowed in self.domains.items():
            if j < d:
                bad[:, j] += 2 * (~np.isin(strings[:, j], list(allowed)))
        for j, (lo, hi, integer) in self.bounds.items():
            if j < d:
                v = numeric(j)
                mask = (~np.isfinite(v)) | (v < lo) | (v > hi)
                if integer:
                    mask |= ~np.isclose(v, np.rint(v), rtol=0., atol=1e-8)
                bad[:, j] += 2 * mask
        for j, pattern in self.regexes.items():
            if j < d:
                bad[:, j] += 2 * np.array([re.match(pattern, str(v)) is None for v in raw[:, j]])
        for j, pattern in self.invalid_regexes:
            if j < d:
                bad[:, j] += 2 * np.array([re.search(pattern, str(v)) is not None for v in raw[:, j]])
        anomaly_count = (bad > 0).sum(axis=1)
        for label, value, op, count, j, direction, threshold, baseline in self.cfds:
            if max(j, label) >= d:
                continue
            cond = strings[:, label] == value
            cond &= anomaly_count <= count if op == '<=' else anomaly_count >= count
            delta = numeric(j) - baseline
            if direction == 'DEFICIT':
                delta = -delta
            bad[:, j] += 2 * (cond & (delta >= threshold))
        for predicates, mark in self.dcs:
            if any(p[1] >= d or (p[0] == 'ABS' and p[2] >= d) for p in predicates):
                continue
            mask, targets = np.ones(n, bool), set()
            for p in predicates:
                op, j = p[:2]
                targets.add(j)
                if op == 'ABS':
                    targets.add(p[2])
                    mask &= np.abs(numeric(j) - numeric(p[2])) > p[3]
                elif op == 'EQ':
                    mask &= strings[:, j] == _text(p[2])
                elif op == 'NEQ':
                    mask &= strings[:, j] != _text(p[2])
                else:
                    v, threshold = numeric(j), float(p[2])
                    mask &= {'GTE': np.greater_equal, 'LTE': np.less_equal, 'GT': np.greater, 'LT': np.less}[op](v, threshold)
            if mark is not None:
                targets = {mark}
            for j in targets:
                if j < d:
                    bad[:, j] += 2 * mask
        if include_fds:
            for lhs, rhs in self.fds:
                if max(lhs + (rhs,)) >= d:
                    continue
                groups = {}
                for i in range(n):
                    key = tuple(strings[i, j] for j in lhs)
                    groups.setdefault(key, []).append(i)
                for rows in groups.values():
                    vals, counts = np.unique(strings[rows, rhs], return_counts=True)
                    if len(rows) >= 3 and counts.max() / len(rows) >= .85:
                        bad[rows, rhs] += 2 * (strings[rows, rhs] != vals[counts.argmax()])
        return bad


class HybridErrorDetector:
    def __init__(self, iqr_k=1.8, z_k=2.8, iforest_contamination=.08,
                 min_fd_support=3, fd_purity_threshold=.85, random_state=42, fdr=.05):
        self.random_state, self.fdr = random_state, fdr

    def _threshold(self, p):
        """Largest accepted p-value of the Benjamini-Hochberg procedure."""
        values = np.sort(p[np.isfinite(p)])
        accepted = values <= self.fdr * np.arange(1, len(values) + 1) / max(1, len(values))
        return float(values[accepted][-1]) if np.any(accepted) else 0.

    def fit_detect(self, X_num, raw_features=None, cat_col_indices=None,
                   missing_mask=None, rule_spec=None, raw_labels=None, ignore=None):
        X = np.asarray(X_num, float)
        n, d = X.shape
        self.cat_cols_ = set(cat_col_indices or ())
        self.rule_spec_, self.d_ = rule_spec, d
        bad = 2. * (~np.isfinite(X))
        if missing_mask is not None:
            bad = np.maximum(bad, 2. * np.asarray(missing_mask))
        self.center_ = np.nanmedian(X, axis=0)
        self.scale_ = 1.4826 * np.nanmedian(np.abs(X - self.center_), axis=0)
        iqr = np.nanpercentile(X, 75, axis=0) - np.nanpercentile(X, 25, axis=0)
        self.scale_ = np.where(self.scale_ > 1e-12, self.scale_, iqr / 1.349)
        self.scale_ = np.where(self.scale_ > 1e-12, self.scale_, np.nanstd(X, axis=0))
        self.scale_ = np.nan_to_num(self.scale_, nan=1.)
        self.scale_[self.scale_ == 0] = 1.
        self.center_ = np.nan_to_num(self.center_)
        numeric = [j for j in range(d) if j not in self.cat_cols_]
        p = 2. * ndtr(-np.abs((X[:, numeric] - self.center_[numeric]) / self.scale_[numeric]))
        self.p_threshold_ = self._threshold(p)
        bad[:, numeric] += (p <= self.p_threshold_)
        self.bounds_ = [(-np.inf, np.inf)] * d
        cutoff = -ndtri(max(self.p_threshold_, np.finfo(float).tiny) / 2)
        for j in numeric:
            self.bounds_[j] = (self.center_[j] - cutoff * self.scale_[j], self.center_[j] + cutoff * self.scale_[j])
        self.raw_ = np.asarray(raw_features, object) if raw_features is not None else X.astype(object)
        full_raw = np.column_stack((self.raw_, raw_labels)) if raw_labels is not None else self.raw_
        self.label_defects_ = np.zeros(n)
        if rule_spec is not None:
            rules = rule_spec.violations(full_raw)
            bad += rules[:, :d]
            if rules.shape[1] > d:
                self.label_defects_ = rules[:, d]
        if ignore is not None:
            bad[:, ignore] = 0.  # an attribute without any value carries no defect, whatever a rule says
        self.raw_labels_ = raw_labels
        self.X_ = X.copy()
        self.defects_ = bad
        self.fd_tables_ = []
        if rule_spec is not None:
            for lhs, rhs in rule_spec.fds:
                if max(lhs + (rhs,)) >= d:
                    continue
                # The same groups as in the detection: at least three tuples, 85 percent of them agree on the dependent value.
                groups, table = {}, {}
                for i in np.flatnonzero(np.isfinite(X[:, list(lhs) + [rhs]]).all(axis=1)):
                    groups.setdefault(tuple(X[i, list(lhs)]), []).append(X[i, rhs])
                for key, vals in groups.items():
                    values, counts = np.unique(vals, return_counts=True)
                    if len(vals) >= 3 and counts.max() / len(vals) >= .85:
                        table[key] = float(values[counts.argmax()])
                self.fd_tables_.append((lhs, rhs, table))
        return bad, (bad.sum(axis=1) + self.label_defects_) > 0

    def score_candidates(self, candidates, labels=None, encoded_labels=None):
        K, L, d = candidates.shape
        flat = candidates.reshape(-1, d)
        q = evaluate_candidate_defects(candidates, self.bounds_, {})
        if self.rule_spec_ is None:
            return q
        raw = np.empty_like(flat, dtype=object)
        for j in range(d):
            if j in self.cat_cols_:
                mapping = {float(x): value for x, value in zip(self.X_[:, j], self.raw_[:, j]) if np.isfinite(x)}
                raw[:, j] = [mapping.get(float(x), str(x)) for x in flat[:, j]]
            else:
                pairs = []
                for x, value in zip(self.X_[:, j], self.raw_[:, j]):
                    try:
                        v = float(value)
                        if np.isfinite(x) and np.isfinite(v):
                            pairs.append((x, v))
                    except (ValueError, TypeError):
                        pass
                if pairs:
                    pairs = np.asarray(pairs)
                    lo, hi = pairs[pairs[:, 0].argmin()], pairs[pairs[:, 0].argmax()]
                    scale = (hi[1] - lo[1]) / (hi[0] - lo[0]) if hi[0] != lo[0] else 1.
                    raw[:, j] = flat[:, j] * scale + lo[1] - scale * lo[0]
                    # Preserve observed tokens so regex checks see unchanged invalid strings.
                    mapping = {float(x): value for x, value in zip(self.X_[:, j], self.raw_[:, j]) if np.isfinite(x)}
                    for i, x in enumerate(flat[:, j]):
                        if float(x) in mapping:
                            raw[i, j] = mapping[float(x)]
                else:
                    raw[:, j] = flat[:, j]
        if labels is not None and self.raw_labels_ is not None:
            mapping = {float(y): value for y, value in zip(encoded_labels, self.raw_labels_)}
            raw = np.column_stack((raw, [mapping.get(float(v), str(v)) for v in labels.ravel()]))
        q += self.rule_spec_.violations(raw, include_fds=False).sum(axis=1).reshape(K, L)
        for lhs, rhs, table in self.fd_tables_:
            for i, row in enumerate(flat):
                target = table.get(tuple(row[list(lhs)]))
                if target is not None and not np.isclose(row[rhs], target, rtol=1e-7, atol=1e-9):
                    q.ravel()[i] += 2.
        return q


def evaluate_candidate_defects(candidates_X, col_bounds, cat_valid_codes):
    X = np.asarray(candidates_X)
    q = 2. * (~np.isfinite(X)).sum(axis=2)
    for j, (lo, hi) in enumerate(col_bounds):
        if j in cat_valid_codes:
            q += ~np.isin(X[:, :, j], list(cat_valid_codes[j]))
        else:
            q += (X[:, :, j] < lo) | (X[:, :, j] > hi)
    return q


def disguised_missing(X, y, cat_cols=(), min_share=.02, effect=.5):
    """Cells holding a default value in place of a missing one.

    In a continuous column one value repeated four times as often as any other is evidence. In a discrete column the rows sharing the value
    must deviate from their out-of-fold prediction by more than the linear trend of the other rows explains. Only observed cells are judged.
    """
    X, n = np.asarray(X, float), len(X)
    seen = np.isfinite(X)
    flags = np.zeros(X.shape, bool)
    labeled = np.isfinite(y)
    means = np.array([X[seen[:, j], j].mean() if seen[:, j].any() else 0. for j in range(X.shape[1])])
    context = np.column_stack((np.where(seen, X, means), np.where(labeled, y, np.mean(y[labeled]))))
    folds = np.random.RandomState(0).permutation(n) % 5
    for j in range(X.shape[1]):
        obs = seen[:, j]
        col = X[obs, j]
        if not len(col):
            continue
        values, counts = np.unique(col, return_counts=True)
        if j in cat_cols or len(values) <= 3:
            continue
        spread = col.std()
        near = np.abs(values - col.mean()) <= 2. * spread
        frequent = np.flatnonzero(near & (counts >= max(5, min_share * n)) & (counts < .5 * n))
        if not len(frequent):
            continue
        if len(values) > .1 * n:
            top = frequent[counts[frequent].argmax()]
            if counts[top] >= 4 * np.delete(counts, top).max():
                flags[obs, j] = col == values[top]
            continue
        others = np.delete(context, j, axis=1)[obs]
        mean, scale = others.mean(axis=0), others.std(axis=0)
        A = np.column_stack(((others - mean) / np.where(scale > 0, scale, 1.), np.ones(len(col))))
        residual = np.zeros(len(col))
        part = folds[obs]
        for f in range(5):
            fit, held = part != f, part == f
            if not held.any() or not fit.any():
                continue
            w = np.linalg.solve(A[fit].T @ A[fit] + np.eye(A.shape[1]), A[fit].T @ col[fit])
            residual[held] = col[held] - A[held] @ w
        best, strength = None, 0.
        for v in frequent:
            rows = col == values[v]
            trend = np.polyfit(col[~rows], residual[~rows], 1)
            shift = abs(residual[rows].mean() - np.polyval(trend, values[v]))
            error = residual[rows].std() / np.sqrt(rows.sum())
            if shift > effect * spread and shift > 4. * error and shift * rows.sum() > strength:
                best, strength = rows, shift * rows.sum()
        if best is not None:
            flags[obs, j] = best
    return flags
