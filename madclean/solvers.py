"""Candidate repair selection under quality, exposure and cost budgets: core DP, greedy approximation, policy search."""
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from .candidates import BuiltInRepairs
from .consistency import ConsistencyScore
from .detector import HybridErrorDetector, RuleSpec, disguised_missing
from .importance import LinearInfluence, ModelAdapter, Standardizer


# ---------------------------------------------------------------- budgets
def total(weight, choice):
    return float(weight[np.arange(len(choice)), choice].sum())


def feasible(weights, budgets, choice):
    return all(total(w, choice) <= b + 1e-7 * max(1., abs(b)) for w, b in zip(weights, budgets))


def mckp_greedy(gain, cost, budget):
    """Multiple-choice knapsack with one budget: LP-greedy prefix or best single upgrade.

    Returns (choice, value, LP bound).
    """
    K = len(gain)
    rows = np.arange(K)
    cost = np.asarray(cost, float)
    score = np.where(cost <= budget, gain, -np.inf)

    def pick(price):
        """Maximizer of the priced gain, the cheaper option on ties, and the priced optimum."""
        reduced = score - price * cost
        top = reduced.max(axis=1)
        tied = reduced >= (top - 1e-12 * np.abs(top))[:, None]
        return np.where(tied, cost, np.inf).argmin(axis=1), float(top.sum())
    low_choice, free = pick(0.)
    if cost[rows, low_choice].sum() <= budget:
        return low_choice, float(gain[rows, low_choice].sum()), free
    # The price at which every tuple takes its cheapest option: the largest gain per extra cost over that option.
    # A tuple that is not kept has a negative gain of keep, so the slopes are taken relative to the cheapest option, not to zero.
    low = np.where(np.isfinite(score), cost, np.inf).argmin(axis=1)
    extra, base = cost - cost[rows, low][:, None], score[rows, low][:, None]
    with np.errstate(invalid='ignore'):
        slope = np.where((extra > 0) & np.isfinite(score) & np.isfinite(base), (score - base) / np.where(extra > 0, extra, 1.), 0.)
    lo, hi = 0., float(np.max(slope)) * 1.01 + 1e-12
    hi_choice, _ = pick(hi)
    bound = np.inf
    for _ in range(50):
        mid = .5 * (lo + hi)
        choice, priced = pick(mid)
        bound = min(bound, priced + mid * budget)
        if cost[rows, choice].sum() <= budget:
            hi, hi_choice = mid, choice
        else:
            lo, low_choice = mid, choice
    prefix = hi_choice.copy()
    differ = np.flatnonzero(low_choice != hi_choice)
    extra = cost[differ, low_choice[differ]] - cost[differ, hi_choice[differ]]
    gains = gain[differ, low_choice[differ]] - gain[differ, hi_choice[differ]]
    order = np.argsort(-gains / np.maximum(extra, 1e-12), kind='stable')
    take = np.cumsum(extra[order]) <= budget - cost[rows, hi_choice].sum()
    chosen = differ[order][take]
    prefix[chosen] = low_choice[chosen]
    value = float(gain[rows, prefix].sum())
    # One changed tuple. The others keep their gain of keep, which is negative for a tuple that is not kept.
    base = score[:, 0]
    finite = np.isfinite(base)
    if finite.all():
        rest = float(base.sum()) - base
    else:
        rest = np.full(K, -np.inf)
        if (~finite).sum() == 1:
            rest[~finite] = float(base[finite].sum())
    alone = score + rest[:, None]
    i, k = np.unravel_index(np.argmax(alone), alone.shape)
    if alone[i, k] > value:
        prefix, value = np.zeros(K, int), float(alone[i, k])
        prefix[i] = k
    return prefix, value, bound


def reference_budgets(q, r, c, rho_q, rho_r, cost_ratio):
    """S* greedily reduces normalized defect plus exposure within the cost budget; B_q and B_r interpolate from S* to keep."""
    Bc = cost_ratio * float(c.max(axis=1).sum())
    norm = q / max(q[:, 0].sum(), 1e-12) + r / max(r[:, 0].sum(), 1e-12)
    reference, _, _ = mckp_greedy(norm[:, :1] - norm, c, Bc)
    budgets = []
    for w, rho in ((q, rho_q), (r, rho_r)):
        best, keep = total(w, reference), float(w[:, 0].sum())
        budgets.append(best + rho * max(0., keep - best))
    return np.array(budgets + [Bc]), reference


def relative_gains(value, unchanged, limit=1e6):
    """Gain of every candidate over keep, from the predicted effects of all candidates.

    After the model has been refitted on cleaned data, an extreme outlier can make keep worse by many orders of magnitude.
    Such a tuple is not kept, and its repairs are compared with each other. Otherwise its gain would hide all others.
    """
    gain = np.where(unchanged, 0., value - value[:, :1])
    size = np.abs(gain[gain != 0])
    if not len(size):
        return gain
    bound = limit * np.median(size)
    best = np.where(unchanged, -np.inf, value).max(axis=1)
    ruled_out = best - value[:, 0] > bound
    gain[ruled_out] = np.where(unchanged[ruled_out], -bound, value[ruled_out] - best[ruled_out, None])
    return np.maximum(gain, -bound)


def affordable(gain, weights, budgets):
    """A candidate that exceeds a budget on its own cannot be part of a selection."""
    over = np.zeros(gain.shape, bool)
    for w, b in zip(weights, budgets):
        over |= w > b + 1e-7 * max(1., abs(b))
    return np.where(over, -np.inf, gain)


# ---------------------------------------------------------------- dual
def solve_dual(gain, weights, budgets, iterations=120, tol=1e-6):
    """Minimize D(m) = sum_i max_k (G_ik - m.w_ik) + m.B by cutting planes; D(m) bounds the optimum from above."""
    K, L = gain.shape
    rows = np.arange(K)
    scale = np.where(np.abs(budgets) > 1e-7, np.abs(budgets), 1.)
    W = np.stack([w / s for w, s in zip(weights, scale)], axis=2)
    B = budgets / scale
    unit = float(np.maximum(gain, 0.).max(axis=1).sum())
    if not unit > 1e-12:
        size = np.abs(gain[np.isfinite(gain)])
        unit = max(float(size.max()) if len(size) else 1., 1e-12)
    gain, box = gain / unit, 50.
    cuts, rhs = [], []
    point = np.zeros(3)
    best, best_point, visited, early = np.inf, point, [], None
    for step in range(iterations):
        if step == 25:
            early = best_point * unit / scale
        reduced = gain - W @ point
        choice = reduced.argmax(axis=1)
        value = float(reduced[rows, choice].sum() + point @ B)
        slope = B - W[rows, choice].sum(axis=0)
        visited.append(choice)
        if value < best:
            best, best_point = value, point.copy()
        cuts.append(np.r_[slope, -1.])
        rhs.append(slope @ point - value)
        master = linprog(np.r_[np.zeros(3), 1.], A_ub=np.array(cuts), b_ub=np.array(rhs),
                         bounds=[(0., box)] * 3 + [(None, None)], method='highs')
        if master.status != 0 or best - master.fun <= tol * max(abs(best), 1e-12):
            break
        # A damped step keeps the iterates near the incumbent.
        point = .7 * master.x[:3] + .3 * best_point
    return best * unit, best_point * unit / scale, visited, best_point * unit / scale if early is None else early


# ---------------------------------------------------------------- MADClean
def dominated_candidates(gain, W):
    """Candidates that another candidate of the same tuple matches or beats in gain and in every resource."""
    K, L = gain.shape
    out = np.zeros((K, L), bool)
    for j in range(L):
        as_good = (gain[:, j:j + 1] >= gain) & (W[:, j:j + 1] <= W).all(axis=2)
        strictly = (gain[:, j:j + 1] > gain) | (W[:, j:j + 1] < W).any(axis=2)
        out |= as_good & (strictly | (j < np.arange(L)))
    return out


def solve_relaxation(gain, W, budgets, loss, incumbent, size=20000):
    """Basic optimal solution of the linear relaxation over the candidates that are competitive at the dual prices.

    loss holds the net gain that a candidate forgoes. The incumbent keeps the restricted problem feasible.
    Returns the candidate with the largest share for every tuple and the tuples that the solution splits.
    """
    K, L = gain.shape
    rows = np.arange(K)
    choice = loss.argmin(axis=1)
    others = loss[np.isfinite(loss)]
    limit = np.partition(others, K + size)[K + size] if len(others) > K + size else np.inf
    keep = loss < limit
    keep[rows, choice] = keep[rows, incumbent] = True
    open_rows = np.flatnonzero(keep.sum(axis=1) > 1)
    if not len(open_rows):
        return choice, open_rows
    i, k = np.nonzero(keep[open_rows])
    room = budgets - W[rows, choice].sum(axis=0) + W[open_rows, choice[open_rows]].sum(axis=0)
    scale = np.where(np.abs(budgets) > 1e-7, np.abs(budgets), 1.)
    unit = max(np.abs(gain[open_rows[i], k]).max(), 1e-300)
    result = linprog(-gain[open_rows[i], k] / unit, A_ub=(W[open_rows[i], k] / scale).T, b_ub=room / scale,
                     A_eq=csr_matrix((np.ones(len(i)), (i, np.arange(len(i))))), b_eq=np.ones(len(open_rows)), bounds=(0., None), method='highs-ds')
    if result.status != 0:
        return choice, open_rows[:0]
    share = np.zeros((len(open_rows), L))
    share[i, k] = result.x
    choice[open_rows] = share.argmax(axis=1)
    return choice, open_rows[share.max(axis=1) < 1. - 1e-6]


def core_dp(gain, W, budgets, relaxed, core, allowed, grid):
    """Best choice for the core tuples when the others follow the relaxation; None if no choice meets the budgets.

    The states carry true resource totals. The grid keeps one state, the most valuable, per cell.
    """
    rows = np.arange(len(gain))
    room = budgets - W[rows, relaxed].sum(axis=0) + W[core, relaxed[core]].sum(axis=0)
    lows, highs = W[core].min(axis=1), W[core].max(axis=1)
    remaining = np.cumsum(lows[::-1], axis=0)[::-1] - lows
    origin = lows.sum(axis=0)
    width = np.maximum((np.minimum(highs.sum(axis=0), np.maximum(room, origin)) - origin) / np.asarray(grid), 1e-12)
    states, values, trace = np.zeros((1, 3)), np.zeros(1), []
    for t, i in enumerate(core):
        options = np.flatnonzero(allowed[i])
        new = (states[:, None] + W[i, options][None]).reshape(-1, 3)
        val = (values[:, None] + gain[i, options]).ravel()
        parent, action = np.repeat(np.arange(len(states)), len(options)), np.tile(options, len(states))
        ok = np.all(new + remaining[t] <= room + 1e-7 * np.maximum(1., np.abs(budgets)), axis=1)
        new, val, parent, action = new[ok], val[ok], parent[ok], action[ok]
        if not len(val):
            return None
        cell = np.floor((new - lows[:t + 1].sum(axis=0)) / width + 1e-9).astype(np.int64)
        order = np.lexsort((-val, cell[:, 2], cell[:, 1], cell[:, 0]))
        keep = order[np.r_[True, np.any(cell[order][1:] != cell[order][:-1], axis=1)]]
        states, values = new[keep], val[keep]
        trace.append((parent[keep], action[keep]))
    choice, s = relaxed.copy(), int(values.argmax())
    for t in range(len(core) - 1, -1, -1):
        choice[core[t]] = trace[t][1][s]
        s = trace[t][0][s]
    return choice


def solve_core_dp(gain, weights, budgets, reference, core_size=16, grid=(48, 48, 48)):
    """The linear relaxation, then a dynamic program over a small core of tuples.

    A basic optimal solution of the relaxation splits at most three tuples. The core holds the split tuples and the
    tuples with the smallest leads. The result is at least as good as the greedy selection.
    """
    K, L = gain.shape
    gain = affordable(gain, weights, budgets)
    upper, price, visited, early = solve_dual(gain, weights, budgets)  # early: the prices that MADClean-appr uses
    W = np.stack(weights, axis=2).astype(float)
    best, best_value = np.asarray(reference).copy(), total(gain, reference)
    # Prices for slightly smaller budgets give selections that satisfy the original budgets.
    for shrink in (1e-3, 1e-2):
        visited = visited + solve_dual(gain, weights, budgets * (1. - shrink), 60, 1e-5)[2][-8:]
    greedy = [solve_appr(gain, weights, budgets, reference, p)[0] for p in ([price] if np.array_equal(price, early) else [price, early])]
    for choice in visited + greedy:
        value = total(gain, choice)
        if value > best_value and feasible(weights, budgets, choice):
            best, best_value = choice.copy(), value
    net = np.where(dominated_candidates(gain, W), -np.inf, gain - W @ price)
    loss = net.max(axis=1)[:, None] - net
    lead = np.partition(loss, 1, axis=1)[:, 1]
    split = np.zeros(0, int)
    if upper - best_value > 1e-9 * abs(upper):
        relaxed, split = solve_relaxation(gain, W, budgets, loss, best)
        order = lead.copy()
        order[split] = -1.
        core = np.argsort(order, kind='stable')[:core_size]
        # A candidate that forgoes more net gain than the current gap cannot be part of a better selection.
        allowed = loss <= upper - best_value
        allowed[np.arange(K), relaxed] = True
        choice = core_dp(gain, W, budgets, relaxed, core, allowed, grid)
        if choice is not None and total(gain, choice) > best_value and feasible(weights, budgets, choice):
            best, best_value = choice, total(gain, choice)
    gap = max(0., upper - best_value)
    top = np.partition(gain - W @ price, L - 2, axis=1)[:, -2:]  # the lead counts all candidates
    certified = float((top.max(axis=1) - top.min(axis=1) > gap).mean())
    return best, best_value, {'upper_bound': upper, 'value': best_value, 'gap': gap, 'ratio': 1. if upper <= 1e-15 else best_value / upper,
                              'price': price.tolist(), 'split': len(split), 'certified': certified}


# ---------------------------------------------------------------- MADClean-appr
def solve_appr(gain, weights, budgets, reference, price=None, fixed_keep=None):
    """Greedy on the Lagrangian relaxation of the quality and exposure budgets."""
    K = len(gain)
    gain = affordable(gain, weights, budgets)
    q, r, c = weights
    active = np.arange(K) if fixed_keep is None else np.flatnonzero(~fixed_keep)
    dual = solve_dual(gain, weights, budgets, iterations=25)
    if price is None:
        price = dual[1]
    best, best_value, upper = None, -np.inf, np.inf
    if feasible(weights, budgets, reference):
        best, best_value = np.asarray(reference).copy(), total(gain, reference)
    base = np.maximum(price[:2], 0.)
    floor = 1e-3 * np.abs(gain[np.isfinite(gain)]).sum() / np.maximum(np.array([q[:, 0].sum(), r[:, 0].sum()]), 1e-12)
    for factor in (0., 1., 1.02, 1.1, 1.3, 2., 5., 20.):
        mu = base * factor if factor <= 1. else np.maximum(base, floor) * factor
        modified = gain + mu[0] * (q[:, :1] - q) + mu[1] * (r[:, :1] - r)
        choice = np.zeros(K, int)
        solution, _, lp = mckp_greedy(modified[active], c[active], budgets[2])
        choice[active] = solution
        if fixed_keep is None:
            upper = min(upper, lp - mu[0] * (q[:, 0].sum() - budgets[0]) - mu[1] * (r[:, 0].sum() - budgets[1]))
        value = total(gain, choice)
        if value > best_value and feasible(weights, budgets, choice):
            best, best_value = choice, value
    if fixed_keep is not None:
        upper = min(upper, dual[0])  # a selection with some tuples fixed to keep is feasible for the whole problem
    stats = {'value': best_value, 'upper_bound': upper}
    if np.isfinite(upper):
        stats.update(gap=max(0., upper - best_value), ratio=1. if upper <= 1e-15 else best_value / upper)
    return best, best_value, stats


# ---------------------------------------------------------------- MADClean-RL
def solve_rl(gain, weights, budgets, importance, anchors, reward, episodes=60, sigma=.5, lr=.3, seed=0):
    """Policy gradient with parameter-based exploration.

    The policy scores candidate k of tuple i by theta.phi_ik and selects the maximum. phi contains the scaled gain,
    the three resources, the candidate source and source x importance. Only feasible selections can become the incumbent.
    """
    K, L = gain.shape
    rows = np.arange(K)

    def unit(m):
        d = m - m[:, :1]
        size = np.abs(d[d != 0])
        return np.clip(d / max(np.percentile(size[size <= 1e5 * np.median(size)], 90), 1e-12), -3, 3) if len(size) else d
    ranks = (np.argsort(np.argsort(importance)) / max(1, K - 1) - .5) * 2.
    defect = (np.argsort(np.argsort(weights[0][:, 0])) / max(1, K - 1) - .5) * 2.
    shared = np.stack([unit(gain)] + [-unit(w) for w in weights], axis=2)
    excess_scale = np.maximum(np.abs(budgets), 1e-9)
    cache = {}

    def evaluate(choice):
        key = choice.astype(np.int32).tobytes()
        if key not in cache:
            cache[key] = reward(choice)
        over = sum(max(0., total(w, choice) - b) / s for w, b, s in zip(weights, budgets, excess_scale))
        return cache[key], over
    best, best_score, start = None, -np.inf, 0
    for anchor in anchors:
        score, over = evaluate(np.asarray(anchor))
        if over <= 1e-7 and score > best_score:
            best, best_score = np.asarray(anchor).copy(), score
    anchor_score = best_score
    # The search starts from the best feasible anchor, expressed through the source weights it uses.
    frequency = np.bincount(best, minlength=L) / K
    mean = np.r_[.3, .1, .1, .1, 2. * frequency, np.zeros(2 * L)]
    residual = np.zeros((K, L))
    residual[rows, best] = 1.
    rng = np.random.RandomState(seed)
    span = max(abs(best_score) * .01, 1e-3)
    for _ in range(episodes // 2):
        noise = rng.normal(0., sigma, len(mean))
        rewards = []
        for sign in (1., -1.):
            theta = mean + sign * noise
            logits = shared @ theta[:4] + theta[4:4 + L] + ranks[:, None] * theta[4 + L:4 + 2 * L] + defect[:, None] * theta[4 + 2 * L:] + residual
            choice = logits.argmax(axis=1)
            score, over = evaluate(choice)
            if over <= 1e-7 and score > best_score:
                best, best_score = choice.copy(), score
            rewards.append(score - over * span * 10.)
        # Symmetric PGPE update.
        mean = mean + lr * noise / sigma * np.clip((rewards[0] - rewards[1]) / (2. * span), -1., 1.)
    return best, best_score, {'anchor_score': anchor_score, 'score': best_score, 'evaluations': len(cache)}


class ResampledScore:
    """Evaluation metric on the rows and on paired bootstrap resamples of the evaluation set."""
    def __init__(self, y, task, average='macro', resamples=40, seed=0):
        self.y, self.task, self.average = np.asarray(y, float), task, average
        n = len(self.y)
        self.W = np.vstack((np.ones(n), np.random.RandomState(seed).multinomial(n, np.full(n, 1. / n), resamples)))

    def __call__(self, prediction):
        if self.task == 'regression':
            mean = (self.W @ self.y) / self.W.sum(axis=1)
            total_ss = self.W @ self.y ** 2 - self.W.sum(axis=1) * mean ** 2
            return 1. - (self.W @ (self.y - prediction) ** 2) / np.maximum(total_ss, 1e-12)
        classes = np.union1d(self.y, prediction)
        if self.average == 'binary':
            classes = classes[-1:]
        scores, present = 0., 0.
        for k in classes:
            truth, guess = self.y == k, prediction == k
            support = self.W @ truth.astype(float) + self.W @ guess.astype(float)
            scores = scores + np.where(support > 0, 2. * (self.W @ (truth & guess).astype(float)) / np.maximum(support, 1.), 0.)
            present = present + (support > 0)
        return scores / np.maximum(present, 1.)


# ---------------------------------------------------------------- pipeline
def resolution(X):
    """Smallest difference per column that counts as a modified cell.

    An extreme outlier compresses the standardized values of its column, so the limit follows the interquartile range.
    """
    spread = np.percentile(X, 75, axis=0) - np.percentile(X, 25, axis=0)
    return 1e-7 * np.where(spread > 0, np.minimum(1., 1e3 * spread), 1.)


def out_of_fold_predictions(X, y, task, C=1., seed=42):
    """Five-fold linear predictions; labeled tuples only are used for fitting."""
    n = len(X)
    labeled = np.isfinite(y)
    if task == 'classification':
        classes, counts = np.unique(y[labeled], return_counts=True)
        probs = np.zeros((n, len(classes)))
        strat = np.where(labeled, y, classes[counts.argmax()])
        splitter = StratifiedKFold(5, shuffle=True, random_state=seed) if np.unique(strat, return_counts=True)[1].min() >= 5 else KFold(5, shuffle=True, random_state=seed)
        for fit, held in splitter.split(X, strat):
            fit = fit[labeled[fit]]
            model = ModelAdapter(task, 'lr', C, seed).fit(X[fit], y[fit])
            probs[np.ix_(held, np.searchsorted(classes, model.classes_))] = model.model_.predict_proba(X[held])
        return classes[probs.argmax(axis=1)], probs, classes
    prediction = np.empty(n)
    for fit, held in KFold(5, shuffle=True, random_state=seed).split(X):
        fit = fit[labeled[fit]]
        prediction[held] = ModelAdapter(task, 'lr', C, seed).fit(X[fit], y[fit]).predict(X[held])
    return prediction, None, None


@dataclass
class MADCleanConfig:
    variant: str = 'dp'
    task: str = 'classification'
    model_family: str = 'svm'
    C: float = 1.
    alt_rounds: int = 4
    budget_q_ratio: float = 1.
    budget_r_ratio: float = 1.
    budget_c_ratio: float = .85
    core_size: int = 16
    rl_episodes: int = 60
    random_state: int = 42
    damping: float = 1e-2
    zero_quantile: float = .5
    label_low_probability: float = .1
    label_high_probability: float = .9
    min_label_count: int = 10
    detection_fdr: float = .05
    rules_path: Optional[str] = None
    f1_average: str = 'macro'
    kappa: float = 1.
    rescale: bool = True
    gains: str = 'influence'


class MADCleanPipeline:
    def __init__(self, config):
        self.cfg = config

    # ------------------------------------------------------------ candidates
    def build(self, X_train, y_train, raw_features=None, cat_col_indices=None, missing_mask=None,
              external_candidates=None, external_labels=None, feature_names=None, label_name=None,
              raw_labels=None, rule_spec=None):
        """Detect suspects and assemble the candidate table; independent of the downstream model."""
        cfg = self.cfg
        X_input = np.asarray(X_train, float)
        X0 = np.nan_to_num(X_input, nan=0., posinf=0., neginf=0.)
        y0 = np.asarray(y_train, float)
        n, d = X0.shape
        if rule_spec is None and cfg.rules_path is not None:
            rule_spec = RuleSpec.from_file(cfg.rules_path, feature_names, label_name)
        external = [np.asarray(e, float) for e in external_candidates or ()]
        external_missing = [~np.isfinite(e) for e in external]
        external = [np.nan_to_num(e) for e in external]
        # An attribute without any value that no source fills carries no information, so its empty cells are not defects.
        empty = ~np.isfinite(X_input).any(axis=0)
        for E in external:
            empty &= ~(np.abs(E - X0) > resolution(X0)).any(axis=0)
        detector = HybridErrorDetector(random_state=42, fdr=cfg.detection_fdr)
        defects, suspect = detector.fit_detect(X_input, raw_features, cat_col_indices, missing_mask, rule_spec, raw_labels, empty)
        missing_y = ~np.isfinite(y0)
        implicit = disguised_missing(X_input, y0, set(cat_col_indices or ()))
        defects = defects + 2. * implicit
        # Attribute repair: a column with default values can be neutralized, which concerns every tuple.
        neutral = np.flatnonzero(implicit.any(axis=0))
        suspect = suspect | implicit.any(axis=1) | (len(neutral) > 0)
        prediction, probs, classes = out_of_fold_predictions(X0, y0, cfg.task, cfg.C)
        label_value, label_suspect = y0.copy(), missing_y.copy()
        if cfg.task == 'classification':
            counts = np.array([(y0 == c).sum() for c in classes])
            top = probs.argmax(axis=1)
            observed = np.where(missing_y, 0., probs[np.arange(n), np.searchsorted(classes, np.where(missing_y, classes[0], y0))])
            label_suspect |= (observed < cfg.label_low_probability) & (probs.max(axis=1) > cfg.label_high_probability) & (counts[top] >= cfg.min_label_count)
        label_value[label_suspect] = prediction[label_suspect]
        suspect = suspect | label_suspect
        labels = [np.asarray(e, float) for e in external_labels] if external_labels is not None else [y0] * len(external)
        for E, yE in zip(external, labels):
            suspect |= (np.abs(E - X0) > resolution(X0)).any(axis=1) | ~np.isclose(yE, y0, rtol=1e-9, atol=1e-9, equal_nan=True)
        rows = np.flatnonzero(suspect)
        K = len(rows)
        names = ['keep', 'statistic', 'neighbor', 'regression', 'rule']
        repairs = BuiltInRepairs().fit(X0, defects, cat_col_indices or ())
        cand_X = repairs.generate(rows, rule_spec, detector)
        tables, targets = [cand_X], [np.repeat(y0[rows, None], cand_X.shape[1], axis=1)]
        tables.append(repairs.conditional(rows, y0, np.isfinite(y0) & (detector.label_defects_ == 0))[:, None])
        targets.append(y0[rows, None])
        names.append('conditional')
        if external:
            E = np.stack([e[rows] for e in external], axis=1)
            yE = np.stack([l[rows] for l in labels], axis=1)
            tables.append(E)
            targets.append(yE)
            names += ['source%d' % j for j in range(len(external))]
        if label_suspect.any():
            tables.append(X0[rows][:, None])
            targets.append(label_value[rows][:, None])
            names.append('label')
        if len(neutral):
            N = X0[rows].copy()
            N[:, neutral] = np.array([X_input[~implicit[:, j] & np.isfinite(X_input[:, j]), j].mean() for j in neutral])
            tables.append(N[:, None])
            targets.append(y0[rows, None])
            names.append('neutral')
        # Subset repair: a deleted tuple has no label and contributes no training loss.
        tables.append(X0[rows][:, None])
        targets.append(np.full((K, 1), np.nan))
        names.append('delete')
        cand_X, cand_y = np.concatenate(tables, axis=1), np.concatenate(targets, axis=1)
        base_y = y0[rows, None]
        label_changed = ~np.isclose(cand_y, base_y, rtol=1e-9, atol=1e-9, equal_nan=True)
        c = (np.abs(cand_X - X0[rows, None]) > resolution(X0)).sum(axis=2) + label_changed
        c[:, -1] = d + 1
        cost = c.astype(float)
        mode_y = np.where(np.isfinite(cand_y), cand_y, label_value[rows, None])
        q = np.asarray(detector.score_candidates(cand_X, mode_y if raw_labels is not None else None, np.where(missing_y, label_value, y0)), float)
        unresolved = ~np.isfinite(X_input) | implicit
        if missing_mask is not None:
            unresolved |= np.asarray(missing_mask, bool)
        unresolved[:, empty] = False
        untouched = np.abs(cand_X - X0[rows, None]) <= resolution(X0)
        if len(neutral):
            untouched[:, names.index('neutral')][:, neutral] = False
        q += 2. * (unresolved[rows, None] & untouched).sum(axis=2)
        # A source can leave an observed cell empty or write a detected default value; both are defects of that candidate.
        for j, M in enumerate(external_missing):
            q[:, names.index('source%d' % j)] += 2. * (M[rows] & np.isfinite(X_input[rows])).sum(axis=1)
        for j in neutral:
            defaults = np.unique(X_input[implicit[:, j], j])
            q += 2. * (np.isin(cand_X[:, :, j], defaults) & ~untouched[:, :, j])
        q += 2. * ~np.isfinite(cand_y) + 1.5 * ((label_suspect & ~missing_y)[rows, None] & ~label_changed)
        q[:, 0] = np.maximum(q[:, 0], defects[rows].sum(axis=1))
        q = np.where(c == 0, q[:, :1], q)
        q[:, -1] = 0.
        row_defect = defects.sum(axis=1) + detector.label_defects_ + 2. * label_suspect
        return {'X0': X0, 'y0': y0, 'rows': rows, 'cand_X': cand_X, 'cand_y': cand_y, 'q': q, 'c': cost,
                'names': names, 'row_defect': row_defect, 'dist_y': mode_y, 'strong': (defects.max(axis=1) >= 2)[rows] | label_suspect[rows], 'n_detected': int((row_defect > 0).sum())}

    # ------------------------------------------------------------ selection
    def select(self, P, X_val, y_val, evaluator=None):
        cfg = self.cfg
        labels_v = np.asarray(y_val, float)
        classes = len(np.unique(labels_v[np.isfinite(labels_v)])) if cfg.task == 'classification' else None
        X0, y0, rows, cand_X, cand_y, q, c = (P[k] for k in ('X0', 'y0', 'rows', 'cand_X', 'cand_y', 'q', 'c'))
        K, L, d = cand_X.shape
        R = np.arange(K)
        stats = {'variant': cfg.variant, 'n_tuples': len(X0), 'n_suspect': K, 'rounds': []}
        X, y = X0.copy(), y0.copy()
        if K == 0:
            return X, y, stats
        observed = y0[np.isfinite(y0)]
        shift, scale = 0., 1.
        if cfg.task == 'regression':
            shift = float(np.median(observed))
            scale = max(float(np.std(observed)), float(np.percentile(observed, 75) - np.percentile(observed, 25)) / 1.349, 1e-6)
        flat, flat_y, dist_y = cand_X.reshape(-1, d), ((cand_y - shift) / scale).ravel(), ((P['dist_y'] - shift) / scale).ravel()
        scaler = self.scaler_ = Standardizer(X0) if cfg.rescale else None
        evaluator = evaluator or self.make_evaluator(X_val, y_val)

        def apply(selection):
            X1, y1 = X0.copy(), y0.copy()
            X1[rows], y1[rows] = cand_X[R, selection], cand_y[R, selection]
            return X1, y1
        scores = {}

        def reward(selection):
            key = selection.astype(np.int32).tobytes()
            if key not in scores:
                scores[key] = np.atleast_1d(evaluator(*apply(selection)))
            # Gain over the input table, lowered by kappa standard deviations across paired resamples.
            gap = scores[key] - scores[keep_key]
            return float(gap[0] - cfg.kappa * gap[1:].std()) if len(gap) > 1 else float(gap[0])
        keep_key = np.zeros(K, int).astype(np.int32).tobytes()
        scores[keep_key] = np.atleast_1d(evaluator(X0, y0))
        uniform = [np.zeros(K, int)] + [np.full(K, k) for k in range(1, L)]
        # Delete exactly the tuples with detected defects.
        uniform.append(np.where(P['row_defect'][rows] > 0, L - 1, 0))
        # The same repairs restricted to tuples with hard evidence: missing, rule-violating or default values.
        if P['strong'].any() and not P['strong'].all():
            uniform += [np.where(P['strong'], k, 0) for k in range(1, L)]
        choice, value, solutions = None, -np.inf, []
        for round_index in range(max(1, cfg.alt_rounds)):
            if round_index:
                X, y = apply(choice)
            ys = (y - shift) / scale
            fit = np.isfinite(ys)
            adapter = ModelAdapter(cfg.task, cfg.model_family, cfg.C, cfg.random_state, cfg.damping, scaler=scaler, table_size=len(X0), table_classes=classes).fit_head(X[fit], ys[fit])
            adapter.set_evaluation(np.asarray(X_val, float), (np.asarray(y_val, float) - shift) / scale)
            if round_index == 0:
                # Exposure and budgets refer to the input table and stay fixed.
                importance = adapter.sample_importance(X0[rows], np.where(np.isfinite(y0[rows]), (y0[rows] - shift) / scale, dist_y.reshape(K, L)[:, 0]))
                psi = np.ones_like(q)
                psi[:, 1:] = np.minimum(1., q[:, 1:] / np.maximum(q[:, :1], 1.))
                weights = (q, np.where(c == 0, 1., psi) * importance[:, None], c)
                budgets, reference = reference_budgets(*weights, cfg.budget_q_ratio, cfg.budget_r_ratio, cfg.budget_c_ratio)
                stats['budgets'] = budgets.tolist()
                for start in uniform + [reference]:
                    if feasible(weights, budgets, start) and reward(start) > value:
                        choice, value = start.copy(), reward(start)
                stats['start'] = {'score': value, 'slot': P['names'][choice[0]] if (choice == choice[0]).all() else 'mixed'}
                if (choice != 0).any():
                    X, y = apply(choice)
                    ys = (y - shift) / scale
                    fit = np.isfinite(ys)
                    adapter.fit_head(X[fit], ys[fit])
                    adapter.set_evaluation(np.asarray(X_val, float), (np.asarray(y_val, float) - shift) / scale)
            gain = relative_gains(adapter.influence_projection(flat, flat_y).reshape(K, L), c == 0)
            if cfg.gains == 'consistency':
                consistency = ConsistencyScore(task=cfg.task, init_tau=.8).fit(X[fit], ys[fit])
                distance = consistency.mahalanobis_squared(flat, dist_y).reshape(K, L)
                consistency_gain = distance[:, :1] - distance
                modified = c > 0
                # The consistency score takes the place of the estimated gains.
                gain = np.where(modified, consistency_gain, 0.) / max(np.mean(np.abs(consistency_gain[modified])), 1e-12)
            if cfg.variant == 'appr':
                fixed = (P['row_defect'][rows] == 0) & (importance < np.quantile(importance, cfg.zero_quantile)) & (choice == 0)
                target, _, info = solve_appr(gain, weights, budgets, np.where(fixed, 0, reference), None, fixed)
                if target is None:
                    target, _, info = solve_appr(gain, weights, budgets, reference)
            else:
                target, _, info = solve_core_dp(gain, weights, budgets, reference, cfg.core_size)
                fixed = (P['row_defect'][rows] == 0) & (importance < np.quantile(importance, cfg.zero_quantile)) & (choice == 0)
                greedy = solve_appr(gain, weights, budgets, np.where(fixed, 0, reference), None, fixed)[0]
                if greedy is not None and feasible(weights, budgets, greedy) and total(gain, greedy) > total(gain, target):
                    target = greedy
            solutions.append(target)
            # Move towards the solver's selection along the largest gains; the step is chosen on the evaluation set.
            delta = gain[R, target] - gain[R, choice]
            order = np.argsort(-delta, kind='stable')
            order = order[(target != choice)[order]]
            best_step = None
            for step in (.02, .05, .1, .2, .4, .7, 1.):
                trial = choice.copy()
                moved = order[:int(np.ceil(step * len(order)))]
                trial[moved] = target[moved]
                if feasible(weights, budgets, trial) and reward(trial) > value:
                    best_step, value = (step, trial), reward(trial)
            record = dict(info, step=best_step[0] if best_step else 0., score=value)
            stats['rounds'].append(record)
            if best_step is None:
                break
            choice = best_step[1]
        X, y = apply(choice)
        last = info  # the knapsack of the last round
        if cfg.variant == 'rl':
            greedy, _, _ = solve_appr(gain, weights, budgets, reference)
            anchors = [choice, greedy, reference] + solutions + uniform
            choice, _, info = solve_rl(gain, weights, budgets, importance, anchors, reward, cfg.rl_episodes, seed=cfg.random_state)
            stats['rl'] = info
            X, y = apply(choice)
        # The bound of the last knapsack also bounds the estimated gain of the returned selection.
        if 'upper_bound' in last:
            stats['returned'] = {'gain': total(gain, choice), 'upper_bound': last['upper_bound'], 'gap': max(0., last['upper_bound'] - total(gain, choice))}
        stats['n_modified'] = int((c[R, choice] > 0).sum())
        stats['slots'] = {P['names'][k]: int(v) for k, v in enumerate(np.bincount(choice, minlength=L)) if v}
        self.choice_ = choice
        return X, y, stats

    def make_evaluator(self, X_val, y_val):
        cfg = self.cfg
        Xv, yv = np.asarray(X_val, float), np.asarray(y_val, float)
        classes = len(np.unique(yv[np.isfinite(yv)])) if cfg.task == 'classification' else None

        metric = ResampledScore(yv, cfg.task, cfg.f1_average)

        def evaluate(X, y):
            fit = np.isfinite(y)
            if fit.sum() < 10 or len(np.unique(y[fit])) < 2:
                return np.full(len(metric.W), -1e9)
            shift, scale = 0., 1.
            if cfg.task == 'regression':
                shift = float(np.median(y[fit]))
                scale = max(float(np.std(y[fit])), float(np.percentile(y[fit], 75) - np.percentile(y[fit], 25)) / 1.349, 1e-6)
            model = ModelAdapter(cfg.task, cfg.model_family, cfg.C, cfg.random_state, scaler=self.scaler_, table_size=len(X), table_classes=classes).fit(X[fit], (y[fit] - shift) / scale)
            return metric(model.predict(Xv) * scale + shift)
        return evaluate

    def clean(self, X_train, y_train, X_val, y_val, return_y=False, **inputs):
        P = self.build(X_train, y_train, **inputs)
        X, y, stats = self.select(P, X_val, y_val)
        # A cell that was missing stays missing unless the selected action changes it.
        X = np.where(~np.isfinite(np.asarray(X_train, float)) & (X == P['X0']), np.nan, X)
        return (X, y, stats) if return_y else (X, stats)


def low_defect_tuples(X, y, task, share=.3):
    """Validation data without clean tuples: the held-out dirty tuples with the fewest detected defects, including ties."""
    defect = MADCleanPipeline(MADCleanConfig(task=task)).build(X, y)['row_defect']
    return defect <= np.quantile(defect, share)
