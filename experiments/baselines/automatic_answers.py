"""ActiveClean and Comet without clean training data.

In their original setting, ActiveClean asks for the clean values of the records that it selects, and Comet asks for the
clean values of the erroneous cells of the features that it cleans. Here the automatic cleaner with the highest mean
validation score among the cleaners that keep every training tuple and read no clean training data answers these
queries, so neither method reads a clean training value. The functions call the implementations in the baselines folder of the DemandClean
repository (https://github.com/qzkinhit/DemandClean), which is passed as `baselines_dir`.
"""
import sys
from pathlib import Path

import numpy as np


class MissingAutomaticAnswer(RuntimeError):
    pass


class AutomaticOracle:
    """Answers a query for training rows with the rows of the automatic cleaner."""

    def __init__(self, dirty, answers, columns):
        self.ids = dirty['index'].to_numpy(np.int64)
        self.answers = answers.set_index('index', drop=False)
        if not self.answers.index.is_unique:
            raise ValueError('the automatic answers contain a training row twice')
        self.columns = list(columns)
        self.served_positions = []
        self.served_ids = []
        self.calls = 0

    def __call__(self, positions):
        positions = [int(p) for p in positions]
        ids = [int(self.ids[p]) for p in positions]
        absent = [i for i in ids if i not in self.answers.index]
        if absent:
            raise MissingAutomaticAnswer('the automatic cleaner deleted training rows that were queried, ids ' + str(absent[:12]))
        if set(positions) & set(self.served_positions):
            raise RuntimeError('ActiveClean queried a training row twice')
        self.calls += 1
        self.served_positions.extend(positions)
        self.served_ids.extend(ids)
        return self.answers.loc[ids, self.columns].reset_index(drop=True).copy()


def _activate(baselines_dir):
    baselines_dir = Path(baselines_dir)
    sys.path.insert(0, str(baselines_dir))
    sys.path.insert(0, str(baselines_dir / 'runners'))


def activeclean(dirty, answers, validation, cfg, baselines_dir, log):
    """ActiveClean selects up to 500 records in batches of 50, and the automatic cleaner supplies their values."""
    _activate(baselines_dir)
    from Methods.ActiveClean.activeclean_core import ActiveCleanConfig, run_activeclean
    features = cfg['feature_cols']
    label = cfg['label_col']
    oracle = AutomaticOracle(dirty, answers, ['index'] + features + [label])
    params = ActiveCleanConfig(feature_cols=features, categorical_cols=cfg.get('categorical_cols', []),
                               label_col=label, task=cfg['task'], budget_rows=min(500, len(dirty)),
                               batch_size=50, seed=42, clock_cols=cfg.get('clock_cols', []))
    result = run_activeclean(dirty.copy(), validation, oracle, params, log=log)
    selected = np.asarray(result.cleaned_positions, dtype=int)
    repaired = dirty.copy()
    if len(selected):
        selected_ids = dirty.iloc[selected]['index'].to_numpy(np.int64)
        repaired.loc[selected, features + [label]] = answers.set_index('index').loc[selected_ids, features + [label]].to_numpy()
    info = {'native_info': result.info, 'native_history': result.history,
            'row_cleaning_steps': np.asarray(result.cleaned_step).tolist(),
            'automatic_oracle_calls': oracle.calls, 'automatic_answer_rows': len(oracle.served_positions),
            'automatic_answer_cells': len(oracle.served_positions) * (len(features) + 1),
            'selected_repaired_rows': len(selected), 'training_truth_cells': 0}
    queries = {'served_positions': oracle.served_positions, 'served_training_ids': oracle.served_ids,
               'selected_positions': selected.tolist()}
    return repaired, params.as_dict(), info, queries


def comet(dirty, answers, validation, cfg, encoder, baselines_dir, jobs, log):
    """Comet treats the cells where the automatic cleaner differs from the dirty table as erroneous and cleans them
    step by step within its cost budget, taking the values of the automatic cleaner."""
    _activate(baselines_dir)
    from Methods.Comet.comet import Comet, classify_errors
    from run_comet import model_factory, metric_fn, make_report
    ordered = answers.set_index('index', drop=False)
    ids = dirty['index'].to_numpy(np.int64)
    absent = [int(i) for i in ids if i not in ordered.index]
    if absent:
        raise MissingAutomaticAnswer(f'the automatic answers miss {len(absent)} training rows, ids ' + str(absent[:12]))
    ordered = ordered.loc[ids].reset_index(drop=True)
    X_dirty, y_dirty = encoder.raw_encode(dirty)
    feature_answers = dirty.copy()
    feature_answers.loc[:, encoder.features] = ordered[encoder.features].to_numpy()
    X_answer, _ = encoder.raw_encode(feature_answers)
    X_val, y_val = encoder.encode(validation)
    observed = np.isfinite(y_val)
    X_val, y_val = X_val[observed], y_val[observed]
    mask = ~np.isclose(X_dirty, X_answer, rtol=1e-12, atol=1e-12, equal_nan=True)
    is_cat = np.array([c in encoder.cat for c in encoder.features])
    error_codes = classify_errors(mask, X_dirty, X_answer, is_cat)
    model_name = cfg['comet_utility_model']
    factory = model_factory(model_name, cfg['task'])
    prototype = factory()
    estimator_configuration = prototype.get_params(deep=False) if hasattr(prototype, 'get_params') else {'alpha': prototype.alpha}
    metric = 'macro_f1' if cfg['task'] == 'classification' else 'r2'
    core = Comet(factory, metric_fn(metric), report_fn=make_report(cfg['task']), cost_budget=50,
                 gt_budget=None, step_fraction=.01, cost_model='constant', select_positives=True,
                 cleaner_seed=42, n_jobs=jobs, log=log,
                 target_dtype=int if cfg['task'] == 'classification' else float)
    result = core.run(X_dirty, X_answer, y_dirty, X_val, y_val, error_codes, is_cat,
                      encoder.scaler.mean_, encoder.scaler.scale_, feature_names=encoder.features)
    repaired = dirty.copy()
    for row, col in result.cleaned_cells:
        feature = encoder.features[col]
        repaired.at[int(row), feature] = ordered.at[int(row), feature]
    parameters = {'cost_budget': 50, 'gt_budget': None, 'step_fraction': .01, 'cost_model': 'constant',
                  'select_positives': True, 'uncertainty_weight': core.uncertainty_weight,
                  'pollution_steps': core.pollution_steps, 'polluter_seeds': list(core.seeds),
                  'cleaner_seed': 42, 'n_jobs': jobs, 'metric': metric, 'utility_model': model_name,
                  'utility_estimator': estimator_configuration, 'target_dtype': 'int' if cfg['task'] == 'classification' else 'float'}
    info = {'cost_used': result.cost_used, 'iterations': result.iterations, 'attempts': result.attempts,
            'stop_reason': result.stop_reason, 'initial_validation_score': result.initial_score,
            'final_validation_score': result.final_score, 'native_seconds': result.secs,
            'automatic_answer_feature_cells_available': int(mask.sum()),
            'automatic_answer_cells_consumed': len(result.consumed_cells),
            'automatic_answer_cells_applied': len(result.cleaned_cells), 'training_truth_cells': 0,
            'native_steps': result.steps}
    queries = {'consumed_position_cells': result.consumed_cells, 'applied_position_cells': result.cleaned_cells,
               'trace': result.trace}
    return repaired, parameters, info, queries
