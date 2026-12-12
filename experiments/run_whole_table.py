"""Select one built in repair for the whole training table on each validation division."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
from build_problems import DATASETS, dataset_name, write_csv
from run_benchmark import MODELS, class_count, divisions, fit_model, load, primary_score
from madclean.importance import Standardizer


def choices(problem):
    names, rows = problem['names'], problem['rows']
    for k, name in enumerate(names):
        yield name, np.full(len(rows), k)
    yield 'delete_detected', np.where(problem['row_defect'][rows] > 0, names.index('delete'), 0)
    strong = problem['strong']
    if strong.any() and not strong.all():
        for k, name in enumerate(names[1:], 1):
            yield 'strong_' + name, np.where(strong, k, 0)


def candidates(task, problem):
    rows = problem['rows']
    seen = set()
    for name, choice in choices(problem):
        X, y = problem['X0'].copy(), problem['y0'].copy()
        idx = np.arange(len(rows)), choice
        X[rows], y[rows] = problem['cand_X'][idx], problem['cand_y'][idx]
        valid = y[np.isfinite(y)]
        if len(valid) < 3 or (task == 'classification' and len(np.unique(valid)) < 2):
            continue
        # Keep the first repair that produces each distinct training table.
        key = sha256(X.tobytes()).digest(), sha256(y.tobytes()).digest()
        if key not in seen:
            seen.add(key)
            yield name, X, y


def select(dataset, model):
    task, problem, data = load(dataset, sources=())
    X = np.vstack((data['X_val'], data['X_test']))
    y = np.concatenate((data['y_val'], data['y_test']))
    splits = list(divisions(len(data['y_val']), len(y), 6))
    val, test = splits[0]
    scaler = Standardizer(data['X_dirty'])
    classes = class_count(task, y[val])
    validation, predictions = {}, {}
    for name, A, b in candidates(task, problem):
        scores, original = [], []
        for seed in range(3):
            fitted, shift, scale = fit_model(task, model, A, b, scaler, len(A), classes, seed)
            scores.append(primary_score(task, y[val], fitted.predict(X[val]) * scale + shift))
            original.append(fitted.predict(X[test]) * scale + shift)
            if seed == 0:
                # The five random divisions share the training table and the first fit.
                pooled = fitted.predict(X) * scale + shift
        validation[name] = [np.mean(scores)] + [primary_score(task, y[v], pooled[v]) for v, _ in splits[1:]]
        predictions[name] = [original] + [[pooled[t]] for _, t in splits[1:]]

    rows = []
    for i, (_, test) in enumerate(splits):
        pick = max(validation, key=lambda name: validation[name][i])
        score = np.mean([primary_score(task, y[test], pred) for pred in predictions[pick][i]])
        rows.append(dict(dataset=dataset_name(dataset), model=model.upper(), division=i,
                         repair=pick, validation=validation[pick][i], test=score))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='nasa', choices=DATASETS)
    parser.add_argument('--model', default='lr', choices=MODELS)
    parser.add_argument('--output', type=Path, help='CSV of selected repairs and scores by division')
    args = parser.parse_args()
    rows = select(args.dataset, args.model)
    write_csv(args.output, rows)
    for row in rows:
        print(row['division'], row['repair'], row['validation'], row['test'])
    print('Mean test score', np.mean([row['test'] for row in rows]))


if __name__ == '__main__':
    main()
