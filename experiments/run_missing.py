"""Missing values (MCAR, MAR, MNAR) and flipped labels with a linear SVM (Table 10).

The corrupted training tables are in data/missing/, one file per table, mechanism, rate and run. The outputs of a
nearest-neighbor and of an iterative regression imputer are additional candidate sources of MADClean.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_problems import dataset_name, write_csv
from madclean import MADCleanConfig, MADCleanPipeline, ModelAdapter
from run_controlled import load, svm_score
METHODS = dict(clean='Clean table', mean='Mean', knn='kNN', iterative='Iterative', dp='MADClean', appr='MADClean-appr', rl='MADClean-RL')


def impute(X, method):
    if method == 'knn':
        return KNNImputer(n_neighbors=5).fit_transform(X)
    return IterativeImputer(random_state=0, max_iter=10, n_nearest_features=20 if X.shape[1] > 20 else None).fit_transform(X)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='nasa', choices=('cancer', 'nasa', 'soil'))
    parser.add_argument('--mechanism', default='mnar', choices=('mcar', 'mar', 'mnar', 'label_flip'))
    parser.add_argument('--rate', type=int, default=30, choices=(10, 20, 30))
    parser.add_argument('--run', type=int, default=0, choices=(0, 1, 2))
    parser.add_argument('--method', default='rl', choices=tuple(METHODS))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    task, Xc, y, train, val, test = load(args.dataset)
    with np.load(ROOT / 'data/missing' / ('%s__%s__%d__%d.npz' % (args.dataset, args.mechanism, args.rate, args.run))) as z:
        X, b = z['X'], z['y']
    hole = ~np.isfinite(X)
    if args.mechanism != 'label_flip':
        # Fit the shared transform on observed training cells only.
        mean = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        scale[scale == 0] = 1.
        X = (X - mean) / scale
        Xc = (Xc - mean) / scale
    if args.method == 'clean':
        A, u = Xc[train], y[train]
    elif args.method == 'mean':
        A, u = np.where(hole, np.nanmean(X, axis=0), X), b
    elif args.method in ('knn', 'iterative'):
        A, u = impute(X, args.method), b
    else:
        if args.mechanism == 'label_flip':
            ModelAdapter.svm_max_iter = 200000
        sign = 1. if task == 'classification' else -1.
        config = MADCleanConfig(variant=args.method, task=task, model_family='svm', random_state=args.run, kappa=0., rescale=args.mechanism == 'label_flip',
                                budget_q_ratio=1., budget_r_ratio=1., budget_c_ratio=.85, f1_average='binary', rl_episodes=200)
        pipeline = MADCleanPipeline(config)
        problem = pipeline.build(X, b, external_candidates=[impute(X, m) for m in ('knn', 'iterative')] if hole.any() else None)
        A, u, _ = pipeline.select(problem, Xc[val], y[val], evaluator=lambda U, v: sign * svm_score(task, U, v, Xc[val], y[val], range(10)))
    scores = {part: svm_score(task, A, u, Xc[rows], y[rows], range(100, 150)) for part, rows in (('validation', val), ('test', test))}
    write_csv(args.output, [dict(dataset=dataset_name(args.dataset), mechanism=args.mechanism, rate=args.rate, run=args.run, method=METHODS[args.method], **scores)])
    print('%s %s %d%%, %s: test %s %.3f' % (args.dataset, args.mechanism, args.rate, METHODS[args.method], 'F1' if task == 'classification' else 'MSE', scores['test']))


if __name__ == '__main__':
    main()
