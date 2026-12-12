"""Running time on resampled Adult or Skin tables (Figure 7 (e) to (h))."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import resource
import sys
import time
import numpy as np
from build_problems import dataset_name, write_csv
from madclean import MADCleanConfig, MADCleanPipeline, ModelAdapter, solvers
from run_benchmark import METHODS, VARIANTS
from run_controlled import inject, load, svm_score

SOLVERS = dict(dp='solve_core_dp', appr='solve_appr', rl='solve_rl')


@contextmanager
def measure(owner, name):
    original = getattr(owner, name)
    timing = dict(seconds=0., calls=0)

    def timed(*args, **kwargs):
        start = time.perf_counter()
        result = original(*args, **kwargs)
        timing['seconds'] += time.perf_counter() - start
        timing['calls'] += 1
        return result

    setattr(owner, name, timed)
    try:
        yield timing
    finally:
        setattr(owner, name, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='skin', choices=('adult', 'skin'))
    parser.add_argument('--tuples', type=int, default=100000)
    parser.add_argument('--variant', default=MADCleanConfig().variant, choices=VARIANTS)
    parser.add_argument('--rho', type=float, default=.3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.tuples < 10:
        parser.error('use at least 10 training tuples')
    task, X, y, train, val, _ = load(args.dataset)
    r = np.random.RandomState(1207)
    pick = r.choice(len(train), args.tuples, replace=args.tuples > len(train))
    labels = y[train[pick]]
    T = inject(X[train], y[train], 'random', 20, 0)[pick]
    numeric = [j for j in range(X.shape[1]) if len(np.unique(X[train, j])) > 10]
    T[:, numeric] += .01 * X[train][:, numeric].std(axis=0) * r.normal(size=(args.tuples, len(numeric)))
    X_val, y_val = X[val], y[val]
    retraining = 0.

    def evaluate(U, v):
        nonlocal retraining
        start = time.perf_counter()
        score = svm_score(task, U, v, X_val, y_val, (0,))
        retraining += time.perf_counter() - start
        return score

    pipeline = MADCleanPipeline(MADCleanConfig(variant=args.variant, task=task, model_family='svm', f1_average='binary', rescale=False,
                                              random_state=0, budget_q_ratio=args.rho, budget_r_ratio=args.rho))
    with measure(ModelAdapter, 'fit_head') as gains, measure(solvers, SOLVERS[args.variant]) as solver:
        start = time.perf_counter()
        P = pipeline.build(T, labels)
        candidates = time.perf_counter() - start
        _, _, stats = pipeline.select(P, X_val, y_val, evaluator=evaluate)
        seconds = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Solver time includes validation calls during policy search.
    selection = seconds - candidates - gains['seconds'] - retraining
    row = dict(dataset=dataset_name(args.dataset), tuples=args.tuples, variant=METHODS[args.variant],
               seconds=seconds, candidates=candidates, gains=gains['seconds'], retraining=retraining)
    row['peak GB'] = peak / (1024 ** 3 if sys.platform == 'darwin' else 1024 ** 2)
    row['solver seconds'] = solver['seconds']
    row.update(selection=selection, selections=solver['calls'])
    write_csv(args.output, [row])
    print('%d tuples, %d suspicious, %.3f seconds' % (args.tuples, stats['n_suspect'], seconds))


if __name__ == '__main__':
    main()
