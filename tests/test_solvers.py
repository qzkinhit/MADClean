import itertools
import numpy as np
from madclean import mckp_greedy, reference_budgets, solve_appr, solve_core_dp
from madclean.solvers import feasible, total


def instances(count=30, K=6, L=4):
    rng = np.random.RandomState(0)
    for _ in range(count):
        gain = rng.normal(0, 1, (K, L)); gain[:, 0] = 0
        q = rng.uniform(0, 3, (K, L)); q[:, 0] = 3
        r = rng.uniform(0, 1, (K, L)); r[:, 0] = 1
        c = rng.randint(1, 6, (K, L)).astype(float); c[:, 0] = 0
        budgets, reference = reference_budgets(q, r, c, .4, .4, .6)
        yield gain, (q, r, c), budgets, reference, [np.array(x) for x in itertools.product(range(L), repeat=K)]


def test_core_dp_and_certificates():
    for gain, weights, budgets, reference, choices in instances():
        best = max(total(gain, x) for x in choices if feasible(weights, budgets, x))
        choice, value, info = solve_core_dp(gain, weights, budgets, reference)
        assert feasible(weights, budgets, choice) and abs(value - best) < 1e-9 and info['upper_bound'] >= best - 1e-6
        choice, value, info = solve_appr(gain, weights, budgets, reference)
        assert feasible(weights, budgets, choice) and info['upper_bound'] >= best - 1e-6


def test_single_budget_greedy():
    for gain, (_, _, c), budgets, _, choices in instances():
        best = max(total(gain, x) for x in choices if total(c, x) <= budgets[2])
        choice, value, bound = mckp_greedy(gain, c, budgets[2])
        spread = (gain.max(axis=1) - gain.min(axis=1)).max()
        assert total(c, choice) <= budgets[2] + 1e-9 and best - 1e-9 <= bound <= value + spread + 1e-9
