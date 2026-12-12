"""Accuracy of the estimated gains (Section 7.3).

For one table and one model, 100 random candidates are put into the dirty table one at a time, the linear head of the
model is refitted, and the estimated gain is compared with the decrease of the validation loss. The same is done for 60
random selections that change a tenth of the suspicious tuples at once, where the sum of the gains is compared.
"""
import argparse
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from build_problems import CACHE, DATASETS, dataset_name, write_csv
from madclean import ModelAdapter
from madclean.importance import Standardizer
from run_benchmark import MODELS, label_scale, load


def refit(head, Z, y):
    """Parameters of the head refitted on (Z, y), starting from the current ones."""
    A, n = head._design(Z), len(Z)
    reg = np.tile(np.r_[np.full(A.shape[1] - 1, 1. / (n * head.C)), 0.], head.outputs_)
    if head.task == 'regression' and head.family == 'lr':
        return np.linalg.solve(A.T @ A / n + np.diag(reg), A.T @ y / n)

    def objective(theta):
        loss, derivative, _ = head._terms(A, y, theta)
        return float(loss.mean() + .5 * np.dot(reg, theta ** 2)), (derivative.T @ A / n).ravel() + reg * theta
    return minimize(objective, head.theta_, jac=True, method='L-BFGS-B', options={'maxiter': 2000, 'ftol': 1e-14, 'gtol': 1e-9}).x


def check(name, model, count=100, selections=60, cache_dir=CACHE):
    task, P, D = load(name, cache_dir)
    X0, y0, rows, c = P['X0'], P['y0'], P['rows'], P['c']
    K, L, d = P['cand_X'].shape
    shift, scale = label_scale(task, y0)
    ys, yv = (y0 - shift) / scale, (D['y_val'] - shift) / scale
    fit = np.isfinite(ys)
    adapter = ModelAdapter(task, model, 1., 0, 1e-2, scaler=Standardizer(X0)).fit_head(X0[fit], ys[fit]).set_evaluation(D['X_val'], yv)
    cand_y = (P['cand_y'] - shift) / scale
    g = adapter.influence_projection(P['cand_X'].reshape(-1, d), cand_y.ravel()).reshape(K, L)
    gain = np.where(c == 0, 0., g - g[:, :1])
    head, Z = adapter.head_, adapter.represent(X0)
    known = np.isin(yv, head.classes_) if task == 'classification' else np.ones(len(yv), bool)
    ZV, yV = head._design(adapter.represent(D['X_val'][known])), yv[known]
    loss = lambda theta: float(head._terms(ZV, yV, theta)[0].mean())
    base = loss(refit(head, Z[fit], ys[fit]))

    def actual(pairs):
        i, k = pairs[:, 0], pairs[:, 1]
        Zn, yn = Z.copy(), ys.copy()
        Zn[rows[i]], yn[rows[i]] = adapter.represent(P['cand_X'][i, k]), cand_y[i, k]
        keep = np.isfinite(yn) & (np.isin(yn, head.classes_) if task == 'classification' else True)
        return base - loss(refit(head, Zn[keep], yn[keep]))
    rng, changed = np.random.RandomState(0), np.argwhere(c > 0)
    single = changed[rng.choice(len(changed), min(count, len(changed)), replace=False)]
    one = spearmanr([gain[i, k] for i, k in single], [actual(q[None]) for q in single])[0]
    estimated, observed = [], []
    for _ in range(selections):
        i = rng.choice(K, max(1, K // 10), replace=False)
        k = np.array([rng.choice(np.flatnonzero(c[x] > 0)) for x in i])
        estimated.append(gain[i, k].sum())
        observed.append(actual(np.column_stack((i, k))))
    return one, spearmanr(estimated, observed)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='nasa', choices=DATASETS)
    parser.add_argument('--model', default='lr', choices=MODELS)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--selections', type=int, default=60)
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    one, many = check(args.dataset, args.model, args.count, args.selections, args.cache_dir)
    write_csv(args.output, [dict(dataset=dataset_name(args.dataset), model=args.model.upper(), **{'single candidates': one, 'selections': many})])
    print('%s %s: rank correlation %.3f for single candidates, %.3f for selections' % (args.dataset, args.model, one, many))


if __name__ == '__main__':
    main()
