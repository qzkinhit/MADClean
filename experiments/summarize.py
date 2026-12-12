"""Summarize the benchmark comparisons from per-division scores (Section 7.2)."""
import argparse
import collections
import csv
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / 'results'


def compare(name, ours, other):
    a, b = np.round(ours, 3), np.round(other, 3)
    print('%-40s better %d   equal %d   worse %d   mean difference %.3f' %
          (name, (a > b).sum(), (a == b).sum(), (a < b).sum(), np.mean(np.subtract(ours, other))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    parser.add_argument('--dataset', type=str.casefold)
    parser.add_argument('--model', type=str.casefold)
    args = parser.parse_args()

    def wanted(row):
        return (args.dataset is None or args.dataset == row['dataset'].casefold()) and (
                args.model is None or args.model == row['model'].casefold())

    grouped = collections.defaultdict(lambda: collections.defaultdict(dict))
    with (args.results_dir / 'divisions.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            if not wanted(row):
                continue
            method = 'best cleaner' if row['method'].startswith('Best cleaner') else row['method']
            splits = grouped[row['dataset'], row['model']][method]
            division = int(row['division'])
            if division in splits:
                parser.error('duplicate score for %s %s, %s, division %d' % (row['dataset'], row['model'], method, division))
            splits[division] = float(row['test'])
    if not grouped:
        parser.error('no matching benchmark tasks')
    if any('MADClean-RL' not in m or 'best cleaner' not in m for m in grouped.values()):
        parser.error('each task needs scores for MADClean-RL and the best cleaner')
    means = {task: {m: np.mean(list(v.values())) for m, v in by_method.items()} for task, by_method in grouped.items()}
    tasks = sorted(means)
    column = lambda method: [means[t][method] for t in tasks]
    for other in ('best cleaner', 'RetClean', 'Dirty table'):
        if all(other in values for values in means.values()):
            compare('MADClean-RL against ' + other, column('MADClean-RL'), column(other))
    by_dataset = collections.defaultdict(list)
    for (dataset, _), gap in zip(tasks, np.subtract(column('MADClean-RL'), column('best cleaner'))):
        by_dataset[dataset].append(gap)
    gaps = np.array([np.mean(values) for values in by_dataset.values()])
    if len(gaps) > 1:
        samples = np.random.RandomState(0).choice(gaps, (20000, len(gaps)), replace=True).mean(axis=1)
        print('95%% bootstrap interval over the tables %.3f to %.3f' % tuple(np.percentile(samples, [2.5, 97.5])))
    print('mean score   ' + '   '.join('%s %.3f' % (m, np.mean(column(m))) for m in
          ('Dirty table', 'best cleaner', 'MADClean-RL', 'Clean table') if all(m in v for v in means.values())))
    methods = set.intersection(*(set(values) for values in means.values())) - {'Dirty table', 'Clean table', 'best cleaner'}
    top = np.max([column(m) for m in methods], axis=0)
    for m in ('MADClean-RL', 'best cleaner'):
        print('%s: distance to the best of %d methods %.3f on average, %.3f at most' %
              (m, len(methods), (top - column(m)).mean(), (top - column(m)).max()))
    alternatives = args.results_dir / 'alternatives.csv'
    if alternatives.is_file():
        with alternatives.open(newline='') as handle:
            rows = [r for r in csv.DictReader(handle) if (r['dataset'], r['model']) in means]
        for method in ('Column-wise search', 'BoostClean, downstream model'):
            part = [r for r in rows if r['method'] == method]
            if part:
                compare('MADClean-RL against ' + method.split(',')[0],
                        [means[r['dataset'], r['model']]['MADClean-RL'] for r in part], [float(r['score']) for r in part])


if __name__ == '__main__':
    main()
