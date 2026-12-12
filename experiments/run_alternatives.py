"""Compare column-wise search and downstream-model BoostClean (Section 7.2)."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
from build_problems import CACHE, DATASETS, dataset_name, write_csv
from run_benchmark import MODELS, class_count, divisions, fit_model, load, scores
from madclean import MADCleanConfig, MADCleanPipeline
from madclean.importance import Standardizer


def tables(P):
    for k, name in enumerate(P['names']):
        X, y = P['X0'].copy(), P['y0'].copy()
        X[P['rows']], y[P['rows']] = P['cand_X'][:, k], P['cand_y'][:, k]
        yield name, X, y


def column_search(pipeline, P, X_val, y_val, trainings, seed):
    evaluate = pipeline.make_evaluator(X_val, y_val)
    base = None

    def score(X, y):
        gap = evaluate(X, y) - base
        return float(gap[0] - gap[1:].std())
    whole = []
    sources = []
    for name, X, y in tables(P):
        if name != 'delete':
            sources.append((X, y))
        if base is None:
            base = evaluate(X, y)
            whole.append((0., X, y))
        else:
            whole.append((score(X, y), X, y))
    best, X, y = max(whole, key=lambda t: t[0])
    n, d = len(whole), X.shape[1]
    moves = [(j, k) for k, (A, b) in enumerate(sources) for j in range(d + 1)
             if k == 0 or (np.abs(A[:, j] - P['X0'][:, j]).max() > 1e-7 if j < d else not np.allclose(b, P['y0'], equal_nan=True))]
    r, seen = np.random.RandomState(seed), set()
    for j, k in (moves[i] for _ in range(trainings) for i in r.permutation(len(moves))):
        if n >= trainings:
            break
        U, v = X.copy(), y.copy()
        if j < d:
            U[:, j] = sources[k][0][:, j]
        else:
            v = sources[k][1].copy()
        key = hash((U.tobytes(), v.tobytes()))
        if key in seen or (np.array_equal(U, X) and np.array_equal(v, y, equal_nan=True)):
            continue
        seen.add(key)
        value, n = score(U, v), n + 1
        if value > best:
            best, X, y = value, U, v
    return X, y


def boosted_prediction(task, model, P, X_val, y_val, X_test, rounds=5, seed=0):
    scaler, votes, guesses = Standardizer(P['X0']), [], []
    classes = class_count(task, y_val)
    for _, X, y in tables(P):
        keep = np.isfinite(y)
        if keep.sum() >= 10 and len(np.unique(y[keep])) > 1:
            fitted, _, _ = fit_model(task, model, X, y, scaler, len(P['X0']), classes, seed)
            guesses.append(fitted.predict(X_val))
            votes.append(fitted.predict(X_test))
    labels = np.unique(np.concatenate(guesses + votes))
    weight, total = np.full(len(y_val), 1. / len(y_val)), np.zeros((len(X_test), len(labels)))
    for _ in range(rounds):
        error = [weight[g != y_val].sum() for g in guesses]
        k = int(np.argmin(error))
        e = min(max(error[k], 1e-6), 1 - 1e-6)
        alpha = np.log((1 - e) / e) + np.log(max(classes - 1, 1))
        if alpha <= 0:
            break
        total[np.arange(len(X_test)), np.searchsorted(labels, votes[k])] += alpha
        weight = weight * np.exp(alpha * (guesses[k] != y_val))
        weight /= weight.sum()
    return labels[total.argmax(axis=1)] if total.any() else votes[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='flights', choices=DATASETS)
    parser.add_argument('--model', default='svm', choices=MODELS)
    parser.add_argument('--method', default='column', choices=('column', 'boost'))
    parser.add_argument('--trainings', type=int, nargs='+',
                        help='one budget or eight budgets for published seeds 0 to 2 and divisions 1 to 5')
    parser.add_argument('--seeds', type=int, default=3, help='runs on the published division')
    parser.add_argument('--divisions', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error('use at least one seed')
    task, P, D = load(args.dataset, args.cache_dir)
    if args.method == 'boost' and task == 'regression':
        parser.error('BoostClean needs a classification task')
    if args.method == 'column':
        if not args.trainings or len(args.trainings) not in (1, 8) or min(args.trainings) < len(P['names']):
            parser.error('give one or eight training budgets, at least %d each' % len(P['names']))
        if len(args.trainings) == 8 and args.seeds > 3:
            parser.error('give one training budget when using more than three seeds')
    X, y, n = np.vstack((D['X_val'], D['X_test'])), np.concatenate((D['y_val'], D['y_test'])), len(D['y_val'])
    test_scores = []
    for k, (val, test) in enumerate(divisions(n, len(y), args.divisions)):
        if args.method == 'column':
            seeds = range(args.seeds) if k == 0 else (0,)
            offset = 0 if k == 0 else k + 2
            division_scores = []
            for seed in seeds:
                limit = args.trainings[0] if len(args.trainings) == 1 else args.trainings[offset + seed]
                pipeline = MADCleanPipeline(MADCleanConfig(task=task, model_family=args.model, random_state=seed))
                pipeline.scaler_ = Standardizer(P['X0'])
                A, b = column_search(pipeline, P, X[val], y[val], limit, seed)
                _, test_score = scores(task, args.model, A, b, P['X0'], X[val], y[val], X[test], y[test], seed)
                division_scores.append(test_score)
            test_scores.append(np.mean(division_scores))
        else:
            seeds = range(args.seeds) if k == 0 else (0,)
            test_scores.append(np.mean([f1_score(y[test], boosted_prediction(task, args.model, P, X[val], y[val], X[test], seed=seed), average='macro', zero_division=0) for seed in seeds]))
    score = float(np.mean(test_scores))
    method = 'Column-wise search' if args.method == 'column' else 'BoostClean, downstream model'
    write_csv(args.output, [dict(dataset=dataset_name(args.dataset), model=args.model.upper(), method=method, score=score)])
    print('%s: %.3f' % (method, score))


if __name__ == '__main__':
    main()
