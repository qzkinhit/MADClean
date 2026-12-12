"""Render Tables 5 to 10 and Figures 5 to 7 of the paper from the files in results/."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

RESULTS = Path(__file__).resolve().parents[1] / 'results'
DATASETS = 'Adult Beers Cancer Flights HAR Hospital Factory Soccer Bike Mercedes NASA Soil'.split()
SMALL = 'Beers Cancer Flights Hospital NASA Soil'.split()
MODELS = ('SVM', 'LR', 'GBDT', 'MLP')
DP, APPR, RL = 'MADClean', 'MADClean-appr', 'MADClean-RL'
DIRTY, CLEAN = 'Dirty table', 'Clean table'
BEST = 'Best cleaner on validation data'
REFERENCES = (DIRTY, CLEAN, BEST)
RATES = [5, 10, 15, 20, 25]
COSTS = [.02, .05, .10, .20, .40, .85]


def read(root, file):
    return pd.read_csv(root / f'{file}.csv')


def write_tables(root, out):
    stats = read(root, 'dataset_stats')
    stats['task'] = ['R' if pd.isna(n) else f'C ({int(n)})' for n in stats.pop('classes')]
    stats.to_csv(out / 'table-5.csv', index=False, float_format='%.1f')

    scores = read(root, 'benchmark_tables')
    scores = scores[scores['method'] != BEST]
    for number, models in ((6, MODELS[:2]), (7, MODELS[2:])):
        blocks = []
        for model in models:
            part = scores[scores['model'] == model]
            table = part.pivot(index='method', columns='dataset', values='score').loc[part['method'].unique(), DATASETS]
            ranked = table.drop(index=[DIRTY, CLEAN]).round(3)
            average = rankdata(-ranked.to_numpy(), axis=0).mean(axis=1)
            ranks = pd.Series(rankdata(average.round(10), method='min').astype(int), index=ranked.index, dtype='Int64')
            columns = ['model', 'rank', 'method', *DATASETS[:8], 'mean F1', *DATASETS[8:], 'mean R2']
            table['mean F1'], table['mean R2'] = table[DATASETS[:8]].mean(axis=1), table[DATASETS[8:]].mean(axis=1)
            table.insert(0, 'rank', ranks)
            table.insert(0, 'model', model)
            blocks.append(table.reset_index()[columns])
        pd.concat(blocks).to_csv(out / f'table-{number}.csv', index=False, float_format='%.3f')

    read(root, 'nasa_bills').to_csv(out / 'table-8.csv', index=False, float_format='%.1f')

    scores = read(root, 'controlled_errors')
    values = scores.set_index(['dataset', 'error', 'rate', 'method'])['score']
    pairs = (('Cancer', 'Factory'), ('Adult', 'Skin'), ('NASA', 'Soil'))
    methods = (DIRTY, 'Raha+Baran', 'ActiveClean', 'BoostClean', 'Comet', DP, APPR, RL, CLEAN)
    blocks = []
    for left, right in pairs:
        cases = [(error, rate) for error in ('random', 'systematic') for rate in RATES]
        columns = [(d, error, rate) for d in (left, right) for error, rate in cases]
        table = pd.DataFrame([[values.loc[(*case, m)] for case in columns] for m in methods], index=methods)
        sign = 1 if left == 'NASA' else -1
        average = rankdata(sign * table.iloc[1:-1].round(3).to_numpy(), axis=0).mean(axis=1)
        ranks = pd.Series(rankdata(average.round(10), method='min').astype(int), index=methods[1:-1], dtype='Int64')
        mean = table.mean(axis=1)
        table.columns = [f'{side} {error} {rate}%' for side in ('first', 'second') for error, rate in cases]
        table['mean'] = mean
        table.insert(0, 'method', methods)
        table.insert(0, 'rank', ranks)
        table.insert(0, 'metric', 'MSE' if left == 'NASA' else 'F1')
        table.insert(0, 'second dataset', right)
        table.insert(0, 'first dataset', left)
        blocks.append(table)
    pd.concat(blocks).to_csv(out / 'table-9.csv', index=False, float_format='%.3f')

    scores = read(root, 'missing_values_and_labels')
    values = scores.set_index(['dataset', 'mechanism', 'rate', 'method'])['score']
    cases = [(d, mechanism, q) for d in ('NASA', 'Soil', 'Cancer')
             for mechanism in (('label_flip',) if d == 'Cancer' else ('mcar', 'mar', 'mnar'))
             for q in (10, 20, 30)]
    methods = ('Mean', 'kNN', 'Iterative', DP, APPR, RL, CLEAN)
    table = pd.DataFrame([[values.loc[(*case, m)] for case in cases] for m in methods],
                         columns=[f'{d} {mechanism} {q}%' for d, mechanism, q in cases])
    table['mean MSE'], table['mean F1'] = table.iloc[:, :18].mean(axis=1), table.iloc[:, 18:21].mean(axis=1)
    table.insert(0, 'method', methods)
    table.to_csv(out / 'table-10.csv', index=False, float_format='%.3f')


def panel(fig, grid, i, title, letter=None, **options):
    ax = fig.add_subplot(grid[i // 4, i % 4], **options)
    ax.set_title(f'({letter or chr(97 + i)}) {title}', loc='left', fontsize=10)
    if options.get('projection') != 'polar':
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    return ax


def finish(fig, out, number):
    fig.savefig(out / f'figure-{number}.pdf', bbox_inches='tight')
    plt.close(fig)


def radar(ax, labels, series, reference):
    """One polygon per series, with a dashed reference polygon."""
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    closed = np.r_[angles, angles[0]]
    for name, values in series.items():
        ax.plot(closed, np.r_[values, values[0]], marker='o', ms=3, label=name)
    reference = np.broadcast_to(reference, len(labels))
    ax.plot(closed, np.r_[reference, reference[0]], 'k--', lw=1)
    ax.set_xticks(angles, labels, fontsize=7)
    ax.set_ylim(0, 1.03)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), fontsize=7, ncol=2)


def gain_bars(ax, frame, index):
    differences = 100 * frame[[BEST, RL, CLEAN]].subtract(frame[DIRTY], axis=0).groupby(level=index).mean()
    differences = differences.sort_values(RL) if index == 'dataset' else differences.reindex(MODELS[::-1])
    y = np.arange(len(differences))
    ax.barh(y, differences[BEST], color='.75', label='Best cleaner')
    ax.barh(y, differences[RL], height=.45, color='tab:red', label=RL)
    ax.scatter(differences[CLEAN], y, marker='|', s=85, c='black', label=CLEAN)
    ax.set_yticks(y, differences.index)
    ax.set_xlabel('Gain over dirty (points)')
    ax.axvline(0, color='black', lw=.6)
    ax.legend(fontsize=7)


def overview(root, out):
    scores = read(root, 'benchmark_tables').pivot(index=['dataset', 'model'], columns='method', values='score')
    contestants = scores.drop(columns=list(REFERENCES))
    rank = pd.Series(rankdata(-contestants.round(3).to_numpy(), axis=1).mean(axis=0), index=contestants.columns).sort_values(ascending=False)
    selection = read(root, 'selection_problems')
    base = selection['reference selection']
    for column in ('dynamic program', 'greedy', 'no core'):
        selection[column + ' reached'] = (selection[column] - base) / (selection['upper bound'] - base)
    fig = plt.figure(figsize=(15, 8), layout='constrained')
    grid = fig.add_gridspec(2, 4)

    a = panel(fig, grid, 0, 'Mean rank (48 tasks)')
    bars = a.barh(rank.index, rank, color=['tab:red' if k in (DP, APPR, RL) else '.65' for k in rank.index])
    a.bar_label(bars, fmt='%.1f', fontsize=7, padding=2)
    a.set_xlim(0, max(rank) + 2)
    a.tick_params(axis='y', labelsize=7)
    gain_bars(panel(fig, grid, 1, 'Gain by dataset'), scores, 'dataset')

    relative = scores.clip(lower=0).div(contestants.max(axis=1), axis=0).groupby(level='dataset').mean().loc[DATASETS]
    radar(panel(fig, grid, 2, 'Relative score', projection='polar'), DATASETS, relative[[RL, 'UniClean', 'RetClean', 'LLM']].to_dict('list'), relative[DIRTY].to_numpy())
    gain_bars(panel(fig, grid, 3, 'Gain by model'), scores, 'model')

    x = np.arange(len(COSTS))
    strict = selection[selection['rho'] == .3].copy()
    e = panel(fig, grid, 4, 'Gain reached (%)')
    for column, label in (('dynamic program', DP), ('greedy', APPR), ('no core', 'No core')):
        y = (100 * strict[column + ' reached']).groupby(strict['cost budget']).mean()
        e.plot(x, y.reindex(COSTS), 'o-', label=label)
    e.legend(fontsize=7)

    f = panel(fig, grid, 5, 'Gap to the upper bound (%)')
    gap = selection[selection['rho'] >= .3]
    k = gap['suspicious tuples']
    y = np.maximum(100 * (1 - gap['dynamic program reached']), 1e-5)
    f.scatter(k, y, alpha=.28, s=9)
    bins = pd.cut(k, [0, 700, 3000, 15000, np.inf], right=False)
    f.plot(np.exp(np.log(k).groupby(bins, observed=True).mean()),
           y.groupby(bins, observed=True).mean(), 'o-', color='tab:red', label='Mean')
    f.set(xscale='log', yscale='log', xlabel='Suspicious tuples')
    f.legend(fontsize=7)

    g = panel(fig, grid, 6, 'Certified tuples (%)')
    for rho in (0., .1, .3, .5, .7, 1.):
        y = selection[selection['rho'] == rho].groupby('cost budget')['certified share'].mean()
        g.plot(x, 100 * y.reindex(COSTS), 'o-', label=f'ρ = {rho:g}')
    g.legend(fontsize=7)

    h = panel(fig, grid, 7, 'Value of the budgets')
    for what, budget in (('defect', 'defect budget'), ('exposure', 'exposure budget'), ('cost', 'cost capacity')):
        y = (strict[f'{what} price'] * strict[budget] / strict['upper bound']).groupby(strict['cost budget']).mean()
        h.plot(x, y.reindex(COSTS), 'o-', label=what.capitalize())
    h.legend(fontsize=7)
    for ax in (e, g, h):
        ax.set_xticks(x, [f'{100 * cost:g}' for cost in COSTS])
        ax.set_xlabel('Cost budget (%)')
    finish(fig, out, 5)


def controlled(root, out):
    quality = read(root, 'data_quality').query('error == "random"').set_index(['dataset', 'method', 'rho', 'rate']).sort_index()
    chars = read(root, 'data_characteristics').set_index(['dataset', 'method'])
    fig = plt.figure(figsize=(15, 7), layout='constrained')
    grid = fig.add_gridspec(2, 4)
    series = [(RL, 1., RL), (RL, .3, f'{RL}, ρ = 0.3'), (RL, 0., f'{RL}, ρ = 0'),
              ('Raha+Baran', 1., 'Raha+Baran'), ('ActiveClean', 1., 'ActiveClean'), ('Comet', 1., 'Comet')]
    for i, dataset in enumerate(('Cancer', 'NASA', 'Soil', 'Adult')):
        ax = panel(fig, grid, i, f'RMSE, {dataset}')
        ax.plot(RATES, quality.loc[(dataset, RL, 1.), 'RMSE dirty'].reindex(RATES), 'k--', label=DIRTY)
        for method, rho, label in series:
            if (dataset, method, rho) in quality.index.droplevel('rate'):
                ax.plot(RATES, quality.loc[(dataset, method, rho), 'RMSE'].reindex(RATES), 'o-', label=label)
        ax.set_xticks(RATES)
        ax.set_xlabel('Random errors (%)')
        if i == 0:
            ax.legend(fontsize=7, ncol=2)

    ax = fig.add_subplot(grid[1, :2])
    ax.set_title('(e) Mean relative decrease of RMSE', loc='left', fontsize=10)
    sets = ['Cancer', 'NASA', 'Soil', 'Factory', 'Adult', 'Skin']
    for i, (method, rho, label) in enumerate(series[:4]):
        q = quality.xs((method, rho), level=('method', 'rho'))
        ratio = (1 - q['RMSE'] / q['RMSE dirty']).groupby(level='dataset').mean()
        ax.bar(np.arange(len(sets)) + (i - 1.5) * .19, ratio.reindex(sets), width=.18, label=label)
    ax.set_xticks(np.arange(len(sets)), sets)
    ax.legend(fontsize=7, ncol=2)

    labels = ['Mean', 'Variance', 'Features', 'Tuples', 'Target mean', 'Target variance']
    fields = ['feature_mean', 'feature_variance', 'features', 'tuples', 'target_mean', 'target_variance']
    for i, (dataset, letter) in enumerate((('Cancer', 'f'), ('NASA', 'g')), 6):
        ax = panel(fig, grid, i, f'Statistics, {dataset}', letter=letter, projection='polar')
        reference = chars.loc[(dataset, CLEAN), fields].to_numpy(float)
        floor = np.array([1., 1e-9, 1e-9, 1e-9, 1., 1e-9])
        scale = np.maximum(np.abs(reference), floor)
        values = {m: np.maximum(0, 1 - np.abs(chars.loc[(dataset, m), fields].to_numpy(float) - reference) / scale)
                  for m in (RL, 'Preprocessing')}
        radar(ax, labels, values, 1.)
    finish(fig, out, 6)


def scaling(root, out):
    sources = read(root, 'available_cleaners')
    budgets = read(root, 'cost_budgets')
    params = read(root, 'parameters')
    runtime = read(root, 'running_time').sort_values('tuples')
    runtime['seconds per selection'] = runtime['solver seconds'] / runtime['selections']
    scores = read(root, 'benchmark_tables')
    scores = scores[scores['dataset'].isin(SMALL)].groupby('method')['score'].mean()
    fig = plt.figure(figsize=(15, 7), layout='constrained')
    grid = fig.add_gridspec(2, 4)

    a = panel(fig, grid, 0, 'Score vs. cleaners')
    labels = ['0', '3', '6', '9', 'all']
    for m, group in sources[sources['part'] == 'sources'].groupby('method'):
        a.plot(range(5), group.set_index('value')['mean score'].reindex(labels), 'o-', label=m)
    a.set_xticks(range(5), labels)
    a.set_xlabel('Available cleaners')

    b = panel(fig, grid, 1, 'Score vs. cost budget')
    for m, group in budgets[~budgets['method'].str.contains('consistency')].groupby('method'):
        b.plot(range(len(COSTS)), group.set_index('cost budget')['mean score'].reindex(COSTS), 'o-', label=m)
    b.set_xticks(range(len(COSTS)), [f'{v * 100:g}' for v in COSTS])
    b.set_xlabel('Cost budget (%)')

    c = panel(fig, grid, 2, 'Score vs. validation')
    labels = ['0.1', '0.25', '0.5', '1.0', 'dirty tuples']
    p = params[params['parameter'] == 'validation']
    for method, group in p.groupby('variant'):
        c.plot(range(5), group.groupby('value')['score'].mean().reindex(labels), 'o-', label=method)
    best = sources[sources['part'] == 'choice'].set_index('value')['mean score'].rename(index={'1': '1.0'})
    c.plot(range(5), best.reindex(labels), 'o-', label='Best cleaner')
    for label in (DIRTY, CLEAN):
        c.axhline(scores[label], ls=':', label=label)
    c.set_xticks(range(5), ['10', '25', '50', '100', 'dirty'])
    c.set_xlabel('Validation tuples (%)')

    d = panel(fig, grid, 3, 'Score vs. ratio ρ')
    for method, group in params[params['parameter'] == 'rho'].groupby('variant'):
        y = group.groupby(group['value'].astype(float))['score'].mean().sort_index()
        d.plot(y.index, y, 'o-', label=method)
    d.axhline(scores[BEST], ls=':', label='Best cleaner')
    d.axhline(scores[DIRTY], ls='--', color='.5', label=DIRTY)
    d.set_xlabel('Budget ratio ρ')
    for ax in (a, b, c, d):
        ax.legend(fontsize=7, ncol=2)

    for i, title, field, variants in ((4, 'Total time (s)', 'seconds', (DP, RL)),
                                      (5, 'Selection time (s)', 'seconds per selection', (DP, APPR)),
                                      (7, 'Seconds per 1,000 tuples', 'seconds', (DP, RL))):
        ax = panel(fig, grid, i, title)
        for (dataset, variant), group in runtime[runtime['variant'].isin(variants)].groupby(['dataset', 'variant']):
            y = group[field] if i != 7 else 1000 * group[field] / group['tuples']
            ax.plot(group['tuples'], y, 'o-' if dataset == 'Adult' else 's--', label=f'{dataset}, {variant}')
        ax.set(xscale='log', yscale='log', xlabel='Training tuples')
        ax.legend(fontsize=7)

    g = panel(fig, grid, 6, 'Share of time (%)')
    largest = runtime.groupby(['dataset', 'variant'], as_index=False).last()
    left = np.zeros(len(largest))
    for stage in ('candidates', 'gains', 'selection', 'retraining'):
        width = 100 * largest[stage] / largest['seconds']
        g.barh(range(len(largest)), width, left=left, label='Other' if stage == 'selection' else stage.capitalize())
        left += width
    g.set_yticks(range(len(largest)), [f'{q.dataset}, {q.variant}' for q in largest.itertuples()], fontsize=7)
    g.set_xlim(0, 100)
    g.legend(fontsize=7, ncol=2)
    finish(fig, out, 7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=RESULTS)
    parser.add_argument('--output', type=Path, default=Path('paper_artifacts'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(args.results_dir, args.output)
    overview(args.results_dir, args.output)
    controlled(args.results_dir, args.output)
    scaling(args.results_dir, args.output)


if __name__ == '__main__':
    main()
