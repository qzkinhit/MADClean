"""Random and systematic errors with a linear SVM (Table 9 and Figure 6)."""
import argparse
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import f1_score, mean_squared_error
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_problems import dataset_name, write_csv
from madclean import MADCleanConfig, MADCleanPipeline
from run_benchmark import METHODS, VARIANTS
DATASETS = ('cancer', 'nasa', 'soil', 'factory', 'adult', 'skin')


def load(name):
    with np.load(ROOT / 'data/controlled' / (name + '.npz')) as z:
        return str(z['task']), z['X'], z['y'], z['train'], z['val'], z['test']


def inject(X, y, error, rate, seed):
    """Dirty copy of the standardized training tuples."""
    T, k = X.copy(), int(round(len(X) * rate / 100))
    if error == 'random':
        T[np.random.RandomState(1000 + seed).choice(len(X), k, replace=False)] = 3. * X.max(axis=0)
    else:
        j = int(np.argmax(np.nan_to_num([abs(np.corrcoef(X[:, j], y)[0, 1]) if X[:, j].std() > 0 else 0. for j in range(X.shape[1])])))
        T[np.argsort(-X[:, j], kind='stable')[:k], j] = X[:, j].mean()
    return T


def svm_score(task, X, y, X_eval, y_eval, seeds):
    keep, out = np.isfinite(y), []
    if keep.sum() < 10 or len(np.unique(y[keep])) < 2:
        return 0. if task == 'classification' else 1e9
    for s in seeds:
        if task == 'classification':
            model = SGDClassifier(random_state=s, class_weight='balanced').fit(X[keep], y[keep])
            out.append(f1_score(y_eval, model.predict(X_eval), zero_division=0))
        else:
            model = SGDRegressor(loss='epsilon_insensitive', learning_rate='adaptive', random_state=s).fit(X[keep], y[keep])
            out.append(mean_squared_error(y_eval, model.predict(X_eval)))
    return float(np.mean(out))


def main():
    defaults = MADCleanConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='soil', choices=DATASETS)
    parser.add_argument('--error', default='systematic', choices=('random', 'systematic'))
    parser.add_argument('--rate', type=int, default=20, choices=(5, 10, 15, 20, 25))
    parser.add_argument('--variant', default=defaults.variant, choices=VARIANTS)
    parser.add_argument('--rho', type=float, default=defaults.budget_q_ratio)
    parser.add_argument('--seeds', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--quality-output', type=Path)
    args = parser.parse_args()
    seeds = args.seeds if args.seeds is not None else (1 if args.dataset == 'skin' else 3)
    if seeds < 1:
        parser.error('use at least one seed')
    task, X, y, train, val, test = load(args.dataset)
    sign = 1. if task == 'classification' else -1.
    scores, quality = [], []
    for seed in range(seeds):
        D = inject(X[train], y[train], args.error, args.rate, seed)
        config = MADCleanConfig(variant=args.variant, task=task, model_family='svm', random_state=seed, f1_average='binary', budget_q_ratio=args.rho,
                                budget_r_ratio=args.rho, rescale=False)
        pipeline = MADCleanPipeline(config)
        A, b, _ = pipeline.select(pipeline.build(D, y[train]), X[val], y[val], evaluator=lambda U, v: sign * svm_score(task, U, v, X[val], y[val], range(10)))
        scores.append([svm_score(task, U, v, X[test], y[test], range(100, 150)) for U, v in ((D, y[train]), (A, b), (X[train], y[train]))])
        kept = np.isfinite(b)
        rmse = lambda U, rows: float(np.sqrt(np.mean((U[rows] - X[train][rows]) ** 2)))
        quality.append((rmse(D, slice(None)), rmse(D, kept), rmse(A, kept), 1 - kept.mean()))
    metric = 'F1' if task == 'classification' else 'MSE'
    common = dict(dataset=dataset_name(args.dataset), error=args.error, rate=args.rate)
    rows = []
    for method, score in zip(('Dirty table', METHODS[args.variant], 'Clean table'), np.mean(scores, axis=0)):
        rows.append(dict(common, method=method, metric=metric, score=score))
        print('%s: %s %.3f' % (method, metric, score))
    write_csv(args.output, rows)
    q = tuple(np.mean(quality, axis=0))
    write_csv(args.quality_output, [dict(common, method=METHODS[args.variant], rho=args.rho,
              **dict(zip(('RMSE dirty', 'RMSE dirty retained', 'RMSE', 'deleted share'), q)))])
    print('RMSE dirty %.3f   dirty, retained tuples %.3f   cleaned %.3f   deleted share %.3f' % q)


if __name__ == '__main__':
    main()
