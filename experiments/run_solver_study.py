"""Bounds, prices and the value of mixing on benchmark selection problems (Section 7.3)."""
import argparse
from pathlib import Path
import numpy as np
from build_problems import CACHE, DATASETS, dataset_name, write_csv
from madclean import MADCleanConfig, ModelAdapter
from madclean.importance import Standardizer
from madclean.solvers import affordable, reference_budgets, relative_gains, solve_appr, solve_core_dp, total
from run_benchmark import CLEANERS, MODELS, class_count, label_scale, load


def instance(task, P, D, model):
    """Gains and resources of the candidates at the input table."""
    X0, y0, rows, q, c = P['X0'], P['y0'], P['rows'], P['q'], P['c']
    K, L, d = P['cand_X'].shape
    shift, scale = label_scale(task, y0)
    ys = (y0 - shift) / scale
    fit = np.isfinite(ys)
    head = ModelAdapter(task, model, random_state=0, scaler=Standardizer(X0),
                        table_size=len(X0), table_classes=class_count(task, D['y_val'])).fit_head(X0[fit], ys[fit])
    head.set_evaluation(D['X_val'], (D['y_val'] - shift) / scale)
    importance = head.sample_importance(X0[rows], np.where(np.isfinite(y0[rows]), ys[rows], ((P['dist_y'] - shift) / scale)[:, 0]))
    share = np.ones_like(q, float)
    share[:, 1:] = np.minimum(1., q[:, 1:] / np.maximum(q[:, :1], 1.))
    gain = head.influence_projection(P['cand_X'].reshape(-1, d), ((P['cand_y'] - shift) / scale).ravel()).reshape(K, L)
    return relative_gains(gain, c == 0), (q, np.where(c == 0, 1., share) * importance[:, None], c)


def certified(P, G, W, B, price, gap):
    """Share of tuples whose best action leads by more than the gap. Candidates with equal content are one action."""
    net, r = affordable(G, W, B) - sum(p * w for p, w in zip(price, W)), np.arange(len(G))
    best = net.argmax(axis=1)
    label = P['cand_y'][r, best][:, None]
    same = (np.abs(P['cand_X'] - P['cand_X'][r, best][:, None]) <= 1e-9).all(axis=2) & ((P['cand_y'] == label) | (np.isnan(P['cand_y']) & np.isnan(label)))
    return (net.max(axis=1) - np.where(same, -np.inf, net).max(axis=1) > gap).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='nasa', choices=DATASETS)
    parser.add_argument('--model', default='lr', choices=MODELS)
    parser.add_argument('--rho', type=float, nargs='+', default=(1., .7, .5, .3, .1, 0.))
    parser.add_argument('--cost', type=float, nargs='+', default=(.02, .05, .1, .2, .4, .85))
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    task, P, D = load(args.dataset, args.cache_dir)
    G, W = instance(task, P, D, args.model)
    rows = []
    defaults = MADCleanConfig()
    for rho in args.rho:
        for ratio in args.cost:
            B, reference = reference_budgets(*W, rho, rho, ratio)
            _, value, info = solve_core_dp(G, W, B, reference)
            greedy = solve_appr(G, W, B, reference)[1]
            no_core = solve_core_dp(G, W, B, reference, core_size=0)[1]
            share = certified(P, G, W, B, info['price'], info['gap'])
            row = dict(dataset=dataset_name(args.dataset), model=args.model.upper(), rho=rho,
                       **{'cost budget': ratio, 'suspicious tuples': G.shape[0], 'candidates': G.shape[1],
                          'reference selection': total(G, reference), 'upper bound': info['upper_bound'], 'dynamic program': value, 'greedy': greedy,
                          'no core': no_core, 'certified share': share})
            for name, price, budget in zip(('defect', 'exposure', 'cost'), info['price'], B):
                row[name + ' price'] = price
                row[name + ' budget' if name != 'cost' else 'cost capacity'] = budget
            single_ratio = None
            if rho == defaults.budget_q_ratio and ratio == defaults.budget_c_ratio and value > 0:
                single = [G[:, k].sum() for k, n in enumerate(P['names']) if n in CLEANERS and
                          all(total(w, np.full(len(G), k)) <= b + 1e-9 for w, b in zip(W, B))]
                single_ratio = max(0., max(single, default=0.)) / value
                print('best single cleaner: %.1f%% of selection gain' % (100 * single_ratio))
            row['single cleaner share'] = single_ratio
            rows.append(row)
            print('rho %.1f cost budget %g: bound %.5g, dynamic program %.5g, greedy %.5g, certified %.1f%%' %
                  (rho, ratio, info['upper_bound'], value, greedy, 100 * share))
    write_csv(args.output, rows)


if __name__ == '__main__':
    main()
