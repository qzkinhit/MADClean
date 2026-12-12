"""Build benchmark selection problems from the raw tables, rules and cleaner outputs."""
import argparse
import csv
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import sys
import warnings
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from madclean import MADCleanConfig, MADCleanPipeline, RuleSpec
DATASETS = ('adult', 'beers', 'cancer', 'factory', 'flights', 'har', 'hospital', 'soccer', 'bike', 'mercedes', 'nasa', 'soil')
DATASET_NAMES = {'har': 'HAR', 'nasa': 'NASA'}
CACHE = ROOT / 'data' / 'benchmark'
MISSING = ['empty', 'Empty', 'EMPTY', 'nan', 'NaN', 'NULL', 'null']


def read(path):
    table = pd.read_csv(path, low_memory=False)
    table.columns = [c.strip().strip('﻿') for c in table.columns]
    return table.replace(MISSING, np.nan)


class Encoder:
    """Numeric form of a table, fitted on the dirty training tuples."""

    def __init__(self, config, dirty):
        self.label = config['label']
        self.features = [c for c in dirty if c not in ['index', 'id', self.label] + config.get('drop', [])]
        self.categorical = [j for j, c in enumerate(self.features) if c in config['categorical']]
        known = lambda c: {v: i for i, v in enumerate(sorted(dirty[c].dropna().astype(str).unique()))}
        self.codes = {c: known(c) for c in self.features if c in config['categorical']}
        self.codes = {c: m for c, m in self.codes.items() if m}
        self.nearest = config.get('nearest', False)
        self.matches = {}
        try:
            pd.to_numeric(dirty[self.label].dropna(), errors='raise')
        except (ValueError, TypeError):
            self.codes[self.label] = known(self.label)
        X = self.numbers(dirty)[0]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            mean = np.nanmean(X, axis=0)
        self.fill = np.where(np.isfinite(mean), mean, 0.)
        X = np.where(np.isfinite(X), X, self.fill)
        self.mean, self.scale = X.mean(axis=0), X.std(axis=0)
        self.scale[self.scale < 10 * np.finfo(float).eps] = 1.

    def category_codes(self, column, series):
        values = series.where(series.isna(), series.astype(str))
        known = self.codes.get(column, {})
        codes = values.map(known)
        if self.nearest and known:
            unseen = values.notna() & codes.isna()
            matches = self.matches.setdefault(column, {})
            for value in values[unseen].unique():
                if value not in matches:
                    # Ties follow the sorted order of the training categories.
                    ratio, code = max(((SequenceMatcher(None, value, k).ratio(), i)
                                       for k, i in known.items()), key=lambda pair: pair[0])
                    matches[value] = code if ratio >= .3 else np.nan
            if unseen.any():
                codes.loc[unseen] = values[unseen].map(matches)
        return codes

    def numbers(self, table):
        X = np.empty((len(table), len(self.features)))
        for j, c in enumerate(self.features):
            s = table[c]
            if j in self.categorical:
                s = self.category_codes(c, s)
            X[:, j] = pd.to_numeric(s, errors='coerce').to_numpy(float)
        y = table[self.label]
        if self.label in self.codes:  # a class that the training tuples do not contain keeps a code of its own
            y = y.where(y.isna(), y.astype(str))
            y = y.map({v: self.codes[self.label].get(v, -(int.from_bytes(hashlib.sha256(v.encode()).digest()[:6], 'big') + 1)) for v in y.dropna().unique()})
        return X, pd.to_numeric(y, errors='coerce').to_numpy(float)

    def __call__(self, table, keep_missing=False):
        X, y = self.numbers(table)
        return ((X if keep_missing else np.where(np.isfinite(X), X, self.fill)) - self.mean) / self.scale, y


def labeled(part):
    keep = np.isfinite(part[1])
    return part[0][keep], part[1][keep]


def dataset_name(name):
    return DATASET_NAMES.get(name, name.capitalize())


def write_csv(path, rows):
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def build(name, sources=None, exclude=(), *, use_domains=True):
    folder = ROOT / 'data/raw' / name
    config = json.loads((folder / 'config.json').read_text())
    dirty = read(folder / 'train_dirty.csv.gz')
    encode = Encoder(config, dirty)
    X, y = encode(dirty, keep_missing=True)
    order, outputs = [], []
    for cleaner in config['order']:
        if (sources is not None and cleaner not in sources) or cleaner in exclude:
            continue
        table = read(folder / 'cleaners' / (cleaner + '.csv.gz')).set_index('index', verify_integrity=True)
        if not dirty['index'].isin(table.index).all():
            continue
        table = table.loc[dirty['index']].reset_index()
        if config.get('use_training_labels'):
            table[encode.label] = dirty[encode.label]
        # Fill missing cleaner features with training means before standardization.
        outputs.append(encode(table))
        order.append(cleaner)
    rules = RuleSpec.from_file(folder / 'rules.txt', encode.features, encode.label)
    if not use_domains:
        # Only ranges and value sets come from the clean validation tuples.
        rules.bounds.clear()
        rules.domains.clear()
    pipeline = MADCleanPipeline(MADCleanConfig(task=config['task']))
    problem = pipeline.build(X, y, rule_spec=rules, external_candidates=[o[0] for o in outputs], external_labels=[o[1] for o in outputs],
                             raw_features=dirty[encode.features].to_numpy(), cat_col_indices=set(encode.categorical), missing_mask=~np.isfinite(X),
                             feature_names=encode.features, label_name=encode.label, raw_labels=dirty[encode.label].to_numpy())
    problem['names'] = [order[int(n[6:])] if n.startswith('source') else n for n in problem['names']]
    held_out = {part: labeled(encode(read(folder / (part + '_clean.csv.gz')))) for part in ('val', 'test')}
    return dict(task=config['task'], X_dirty=encode(dirty)[0], **{'X_' + p: v[0] for p, v in held_out.items()}, **{'y_' + p: v[1] for p, v in held_out.items()},
                **{'problem_' + k: np.asarray(v) for k, v in problem.items()})


def held_out_dirty(name):
    """Validation and test tuples as they appear in the dirty table, validation tuples first."""
    folder = ROOT / 'data/raw' / name
    encode = Encoder(json.loads((folder / 'config.json').read_text()), read(folder / 'train_dirty.csv.gz'))
    parts = []
    for part in ('val', 'test'):
        keep = np.isfinite(encode(read(folder / (part + '_clean.csv.gz')))[1])
        X, y = encode(read(folder / (part + '_dirty.csv.gz')))
        parts.append((X[keep], y[keep]))
    return np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def save_problem(name, cache_dir):
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (name + '.npz')
    np.savez_compressed(path, **build(name))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--cache-dir', type=Path, default=CACHE)
    args = parser.parse_args()
    for name in (args.dataset,) if args.dataset else DATASETS:
        print(save_problem(name, args.cache_dir).name)


if __name__ == '__main__':
    main()
