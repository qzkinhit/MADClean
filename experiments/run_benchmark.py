"""Run a MADClean variant on a benchmark table (Tables 6 and 7)."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, r2_score
from build_problems import CACHE, DATASETS, ROOT, build, dataset_name, held_out_dirty, save_problem, write_csv
from madclean import MADCleanConfig, MADCleanPipeline, ModelAdapter, low_defect_tuples
from madclean.importance import Standardizer

MODELS = ('svm', 'lr', 'gbdt', 'mlp')
VARIANTS = ('dp', 'appr', 'rl')
METHODS = dict(dp='MADClean', appr='MADClean-appr', rl='MADClean-RL')
CLEANERS = ('activeclean', 'boostclean', 'comet', 'diana', 'diffprep', 'holoclean', 'horizon',
            'learn2clean', 'llm', 'mlimputer', 'saga', 'simpleimputer', 'uniclean')
FEEDBACK = ('activeclean', 'boostclean', 'comet', 'diffprep', 'learn2clean', 'saga')
PAPER_INPUTS = ROOT / 'data' / 'selection'


def load(name, cache_dir=CACHE, sources=None, exclude=(), *, use_domains=True):
    if sources is not None or exclude or not use_domains:
        D = build(name, sources, exclude, use_domains=use_domains)
    else:
        path = cache_dir / (name + '.npz')
        if not path.exists():
            path = save_problem(name, cache_dir)
        with np.load(path, allow_pickle=False) as z:
            D = {k: z[k] for k in z.files}
    problem = {k[8:]: v for k, v in D.items() if k.startswith('problem_')}
    problem['names'], problem['n_detected'] = problem['names'].tolist(), int(problem['n_detected'])
    return str(D['task']), problem, D


def divisions(n_val, n, count):
    yield np.arange(n_val), np.arange(n_val, n)
    for k in range(count - 1):
        rng = np.random.RandomState(7100 + k)
        test = n_val + rng.permutation(n - n_val)
        half = (n - n_val) // 2
        yield rng.permutation(np.concatenate((np.arange(n_val), test[half:])))[:n_val], test[:half]


def class_count(task, y):
    return len(np.unique(y[np.isfinite(y)])) if task == 'classification' else None


def label_scale(task, y):
    if task == 'classification':
        return 0., 1.
    seen = y[np.isfinite(y)]
    return float(np.median(seen)), max(float(np.std(seen)), float(np.ptp(np.percentile(seen, [25, 75]))) / 1.349, 1e-6)


def fit_model(task, model, X, y, scaler, table_size, table_classes, seed):
    fit = np.isfinite(y)
    shift, scale = label_scale(task, y)
    adapter = ModelAdapter(task, model, random_state=seed, scaler=scaler, table_size=table_size, table_classes=table_classes)
    return adapter.fit(X[fit], (y[fit] - shift) / scale), shift, scale


def primary_score(task, truth, prediction):
    if task == 'classification':
        return f1_score(truth, prediction, average='macro', zero_division=0)
    return r2_score(truth, prediction)


def scores(task, model, X, y, X0, X_val, y_val, X_test, y_test, seed):
    if np.isfinite(y).sum() < 10 or len(np.unique(y[np.isfinite(y)])) < 2:
        return -1e9, -1e9
    adapter, shift, scale = fit_model(task, model, X, y, Standardizer(X0), len(X0), class_count(task, y_val), seed)
    return tuple(primary_score(task, b, adapter.predict(A) * scale + shift)
                 for A, b in ((X_val, y_val), (X_test, y_test)))


def run(task, problem, model, variant, seed, X_val, y_val, X_test, y_test, *, guide=None, **options):
    config = MADCleanConfig(variant=variant, task=task, model_family=model, random_state=seed, **options)
    X, y, _ = MADCleanPipeline(config).select(problem, *(guide or (X_val, y_val)))
    X0, y0 = problem['X0'], problem['y0']
    return [scores(task, model, U, v, X0, X_val, y_val, X_test, y_test, seed) for U, v in ((X0, y0), (X, y))]


def main():
    defaults = MADCleanConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='nasa', choices=DATASETS)
    parser.add_argument('--model', default=defaults.model_family, choices=MODELS)
    parser.add_argument('--variant', default=defaults.variant, choices=VARIANTS)
    parser.add_argument('--gains', choices=('influence', 'consistency'), default=defaults.gains)
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument('--without', choices=('cleaners', 'feedback_cleaners'))
    source_options.add_argument('--sources', nargs='+', choices=CLEANERS)
    source_options.add_argument('--paper-input', action='store_true',
                                help='use the paper selection problem for full clean validation')
    parser.add_argument('--rho', type=float, default=defaults.budget_q_ratio, help='budget ratio for defects and exposure')
    parser.add_argument('--cost', type=float, default=defaults.budget_c_ratio, help='cost budget as a share of deleting all suspicious tuples')
    parser.add_argument('--validation-share', type=float, default=1.)
    parser.add_argument('--dirty-validation', action='store_true')
    parser.add_argument('--divisions', type=int, choices=range(1, 7), default=6)
    parser.add_argument('--seeds', type=int, default=3, help='runs on the published division')
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path, help='CSV of validation and test scores by division')
    args = parser.parse_args()
    if not 0 < args.validation_share <= 1 or args.seeds < 1:
        parser.error('use a validation share in (0, 1] and at least one seed')
    sources = () if args.without == 'cleaners' else args.sources
    exclude = FEEDBACK if args.without == 'feedback_cleaners' else ()
    cache_dir = args.cache_dir
    use_domains = not exclude and args.validation_share == 1 and not args.dirty_validation
    if args.paper_input and use_domains:
        cache_dir = PAPER_INPUTS
        if not (cache_dir / (args.dataset + '.npz')).is_file():
            parser.error('no paper selection problem for ' + args.dataset)
    task, problem, D = load(args.dataset, cache_dir, sources, exclude, use_domains=use_domains)
    options = dict(budget_q_ratio=args.rho, budget_r_ratio=args.rho, budget_c_ratio=args.cost, gains=args.gains)
    X, y = np.vstack((D['X_val'], D['X_test'])), np.concatenate((D['y_val'], D['y_test']))
    guide = held_out_dirty(args.dataset) if args.dirty_validation else (X, y)

    def validation(rows, seed):
        if args.validation_share < 1:
            sample = max(10, int(round(args.validation_share * len(rows))))
            rows = np.random.RandomState(seed).permutation(rows)[:sample]
        A, b = guide[0][rows], guide[1][rows]
        if args.dirty_validation:
            keep = np.isfinite(b) & np.isfinite(A).all(axis=1)
            A, b = A[keep], b[keep]
            keep = low_defect_tuples(A, b, task)
            A, b = A[keep], b[keep]
        return A, b

    rows = []
    methods = ('Dirty table', METHODS[args.variant])
    for k, (val, test) in enumerate(divisions(len(D['y_val']), len(y), args.divisions)):
        seeds = range(args.seeds) if k == 0 else (0,)
        # Score every selection on the full clean division.
        results = [run(task, problem, args.model, args.variant, seed, X[val], y[val], X[test], y[test],
                       guide=validation(val, seed if k == 0 else k - 1), **options) for seed in seeds]
        for method, (val_score, test_score) in zip(methods, np.mean(results, axis=0)):
            rows.append(dict(dataset=dataset_name(args.dataset), model=args.model.upper(), method=method,
                             division=k, validation=val_score, test=test_score))
    write_csv(args.output, rows)
    for method in methods:
        print('%s: %.3f' % (method, np.mean([r['test'] for r in rows if r['method'] == method])))


if __name__ == '__main__':
    main()
