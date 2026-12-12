"""Score one method and cost budget on the five random paper divisions."""
import argparse
from itertools import islice
from pathlib import Path

import numpy as np

from build_problems import dataset_name, write_csv
from run_benchmark import CLEANERS, MODELS, PAPER_INPUTS, divisions, load, scores
from madclean import MADCleanConfig, MADCleanPipeline, ModelAdapter


DATASETS = ('beers', 'cancer', 'flights', 'hospital', 'nasa', 'soil')
BUDGETS = (.02, .05, .1, .2, .4, .85)
METHODS = {
    'dp': 'MADClean',
    'appr': 'MADClean-appr',
    'rl': 'MADClean-RL',
    'search': 'Search only',
    'single': 'One cleaner',
    'random': 'Random order',
}
EXCLUDED = ('consensus', 'consensus_changed')


def restrict(problem, drop):
    """Remove named candidate slots without changing the input table or row order."""
    keep = [k for k, name in enumerate(problem['names']) if name not in drop]
    selected = dict(problem, names=[problem['names'][k] for k in keep])
    for key in ('cand_X', 'cand_y', 'q', 'c', 'dist_y'):
        selected[key] = problem[key][:, keep]
    return selected


def source_table(problem, slot):
    X, y = problem['X0'].copy(), problem['y0'].copy()
    rows = problem['rows']
    X[rows], y[rows] = problem['cand_X'][:, slot], problem['cand_y'][:, slot]
    return X, y


def run_division(task, problem, X_dirty, model, method, cost, rho, kappa, X_val, y_val, X_test, y_test):
    X0 = problem['X0']

    def evaluate(X, y):
        return scores(task, model, X, y, X_dirty, X_val, y_val, X_test, y_test, 0)

    total = float(problem['c'][:, -1].sum())
    if method in ('single', 'random'):
        sources = [k for k, name in enumerate(problem['names']) if name in CLEANERS]
        if not sources:
            raise ValueError('the paper problem has no cleaner candidates')
        best = max(sources, key=lambda k: evaluate(*source_table(problem, k))[0])
        if method == 'random':
            results = []
            for seed in range(5):
                order = np.random.RandomState(seed).permutation(len(problem['rows']))
                order = order[np.cumsum(problem['c'][order, best]) <= cost * total]
                X, y = X0.copy(), problem['y0'].copy()
                X[problem['rows'][order]] = problem['cand_X'][order, best]
                y[problem['rows'][order]] = problem['cand_y'][order, best]
                results.append(evaluate(X, y))
            return tuple(np.mean(results, axis=0))
        problem = restrict(problem, [name for name in problem['names']
                                     if name not in ('keep', problem['names'][best])])
        cost = min(1., cost * total / max(float(problem['c'].max(axis=1).sum()), 1e-9))

    config = MADCleanConfig(
        variant={'search': 'rl', 'single': 'dp'}.get(method, method),
        task=task, model_family=model, random_state=0,
        budget_q_ratio=rho, budget_r_ratio=rho, budget_c_ratio=cost,
        kappa=kappa, alt_rounds=1 if method == 'search' else 4,
        rl_episodes=90 if method == 'search' else 60, rescale=True,
    )
    if method == 'search':
        original = ModelAdapter.influence_projection
        try:
            ModelAdapter.influence_projection = lambda self, X, y: np.zeros(len(X))
            X, y, _ = MADCleanPipeline(config).select(problem, X_val, y_val)
        finally:
            ModelAdapter.influence_projection = original
    else:
        X, y, _ = MADCleanPipeline(config).select(problem, X_val, y_val)
    return evaluate(X, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=DATASETS)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--method', required=True, choices=tuple(METHODS))
    parser.add_argument('--cost', required=True, type=float, choices=BUDGETS,
                        help='share of the cost of deleting all suspicious tuples')
    parser.add_argument('--rho', type=float, default=1.)
    parser.add_argument('--kappa', type=float, default=1.)
    parser.add_argument('--output', type=Path, required=True, help='CSV with five division scores')
    args = parser.parse_args()
    if not 0 <= args.rho <= 1 or args.kappa < 0:
        parser.error('rho must be in [0, 1] and kappa must be nonnegative')
    if not (PAPER_INPUTS / (args.dataset + '.npz')).is_file():
        parser.error('no paper selection problem for ' + args.dataset)

    task, problem, data = load(args.dataset, PAPER_INPUTS)
    problem = restrict(problem, EXCLUDED)
    X = np.vstack((data['X_val'], data['X_test']))
    y = np.concatenate((data['y_val'], data['y_test']))
    rows = []
    for division, (val, test) in enumerate(islice(divisions(len(data['y_val']), len(y), 6), 1, None)):
        validation, test_score = run_division(
            task, problem, data['X_dirty'], args.model, args.method, args.cost, args.rho, args.kappa,
            X[val], y[val], X[test], y[test],
        )
        rows.append(dict(dataset=dataset_name(args.dataset), model=args.model.upper(),
                         method=METHODS[args.method], cost=args.cost, division=division,
                         validation=validation, test=test_score))
    write_csv(args.output, rows)
    print('%s: %.3f' % (METHODS[args.method], np.mean([row['test'] for row in rows])))


if __name__ == '__main__':
    main()
