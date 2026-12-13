# MADClean

MADClean cleans a training table for the model that will be trained on it. Imputers, rule engines and learned cleaners generate repairs, but no single cleaner is best for every table and every model. MADClean treats these cleaners as a query optimizer treats physical operators. For every suspicious tuple, it chooses among the repairs of all available cleaners, its own built-in repairs, the deletion of the tuple and the neutralization of an unreliable attribute. The choice maximizes the gain of the model, estimated on the representation that the model has learned, under budgets for the remaining defects, the defects in influential tuples and the number of modified cells.

- Repair selection is equivalent to the three-dimensional multiple-choice knapsack problem. Linear programming duality gives every budget a price, every suspicious tuple a bill of its gain and charges, and every selection an upper bound on the optimum. However large the table is, the relaxation leaves at most three tuples undecided, so it becomes nearly tight when the budget slack outgrows the resource ranges of single tuples.
- On 12 public benchmark tables and four model families, the three solvers take the first three mean ranks among 18 methods, and a greedy selection over one million tuples takes about two seconds.
- Built-in repairs chosen tuple by tuple already outperform the best single cleaner on average, and classifiers trained on the output of MADClean reach a higher mean F1 than those trained on the clean tables.

The repository contains the code of MADClean, the scripts of the main experiments, the benchmark data, and the results behind every experiment of the paper "MADClean: Budgeted Tuple-Level Repair Selection for Model-Aware Data Cleaning".

Three solvers are available.

| Solver | Option | Method |
| --- | --- | --- |
| MADClean | `dp` | linear relaxation and a dynamic program over a small core of tuples |
| MADClean-appr | `appr` | greedy selection by gain per modified cell |
| MADClean-RL | `rl` | policy search on the validation metric |

## Installation

```sh
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Cleaning a table

```python
import numpy as np
from madclean import MADCleanConfig, MADCleanPipeline

config = MADCleanConfig(variant='rl', task='classification', model_family='gbdt')
cleaner = MADCleanPipeline(config)
X_clean, y_clean, report = cleaner.clean(X_train, y_train, X_val, y_val, return_y=True)
```

`X_train` is a numeric array with `NaN` for missing cells. The output of any cleaner that keeps the rows of the table can be passed as `external_candidates=[X_1, X_2, ...]`. Dependencies, value ranges and denial constraints are read from a rule file with `rules_path`. The supported downstream models are `svm`, `lr`, `gbdt` and `mlp`.

`clean()` returns one row per input tuple in the original order. A deleted tuple has a missing label in `y_clean`, and tuples without a label are dropped before training. A cell that is missing in `X_train` stays missing in `X_clean` unless the selected action changes it.

```python
keep = np.isfinite(y_clean)
X_fit, y_fit = X_clean[keep], y_clean[keep]
deleted = np.isnan(y_clean) & ~np.isnan(y_train)
```

## Repository layout

| Path | Content |
| --- | --- |
| `madclean/` | detection, candidates, gains and the three solvers |
| `experiments/` | scripts for the experiments of the paper |
| `data/raw/<table>/` | training, validation and test tuples, rules and table configuration |
| `data/raw/<table>/train_clean.csv.gz` | clean training tuples in the same index order as `train_dirty.csv.gz` |
| `data/raw/<table>/cleaners/` | cleaner outputs for baseline scoring and candidate construction |
| `data/raw/<table>/baselines/` | training outputs of Raha+Baran and RetClean for separate evaluation |
| `data/selection/` | selection problems of the six smaller tables |
| `data/controlled/` | tables for the experiments with controlled errors |
| `data/missing/` | training tables with missing values and flipped labels |
| `results/` | scores and measurements behind the tables and figures of the paper |
| `tests/` | unit tests, run with `python -m pytest tests` after `pip install pytest` |

## Tables and figures of the paper

The following command renders Tables 5 to 10 as CSV files from `results/` and draws the data of Figures 5 to 7 as PDF files in a simpler layout. Means and differences use the unrounded scores in `benchmark_tables.csv`, and wins and ranks compare the scores as printed, with three decimals. `divisions.csv` lists the score of every division with six decimals.

```sh
python experiments/render_paper.py --output paper_artifacts
```

| Paper | Files in `results/` |
| --- | --- |
| Table 5 | `dataset_stats.csv` |
| Tables 6 and 7 | `benchmark_tables.csv`, with the scores of every division in `divisions.csv` |
| Table 8 | `nasa_bills.csv` |
| Table 9 | `controlled_errors.csv` |
| Table 10 | `missing_values_and_labels.csv` |
| Figure 5 (a) to (d) | `benchmark_tables.csv` |
| Figure 5 (e) to (h) | `selection_problems.csv` |
| Figure 6 | `data_quality.csv` and `data_characteristics.csv` |
| Figure 7 (a) to (d) | `available_cleaners.csv`, `cost_budgets.csv` and `parameters.csv`, with the reference lines from `benchmark_tables.csv`. `run_cost_budgets.py` produces every line of Figure 7 (b), and `--gains consistency` gives the model-agnostic score of Section 7.5. |
| Figure 7 (e) to (h) | `running_time.csv`, whose column `selection` holds the time outside candidates, gains and retraining, shown as Other in Figure 7 (g) |
| Section 7.2, column-wise search and ensembles | `alternatives.csv`, whose column `trainings` lists the training budgets of the column-wise search, three for the published division and one for each of the other divisions. |
| Section 7.3, accuracy of the gains | `gain_check.csv` |
| Section 7.3, the value of mixing | `mixing.csv`, the estimated gains of MADClean and of the best single cleaner with the default budgets on the input table, and the defects left when every tuple takes its highest-gain candidate, relative to the dirty table |
| Section 7.5, built-in repairs on all tasks | `builtin_repairs.csv`, and `factorial.csv` for the comparison of whole tables and tuple-by-tuple selection with built-in repairs or all cleaners |
| Section 7.5, a small budget | `nasa_outliers.csv`, the extreme outliers of NASA and the mean R2 of the linear model when some of them are left at random |
| Section 7.5, search length | `search_length.csv`, the validation and test MSE of MADClean-RL on NASA with 25% systematic errors after a given number of policy evaluations |

## Running the experiments

Every script runs one setting and writes its scores to the file given with `--output`. The results were computed with one BLAS thread per process, so set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` to reproduce them exactly.

```sh
# Tables 6 and 7: one table, one model, one solver
python experiments/run_benchmark.py --dataset nasa --model svm --variant rl --output runs/nasa-svm-rl.csv

# Figure 5 (e) to (h)
python experiments/run_solver_study.py --dataset nasa --model lr --output runs/nasa-lr-solvers.csv

# Table 9 and Figure 6
python experiments/run_controlled.py --dataset cancer --error random --rate 10 --variant rl \
  --output runs/cancer-random-10.csv --quality-output runs/cancer-random-10-quality.csv

# Table 10: missing values and flipped labels
python experiments/run_missing.py --dataset soil --mechanism mnar --rate 30 --method rl --output runs/soil-mnar-30.csv

# Figure 7 (a) to (d): other sources, budgets and validation data
python experiments/run_cost_budgets.py --dataset nasa --model lr --method search --cost 0.1 --output runs/nasa-lr-search-10.csv
python experiments/run_benchmark.py --dataset nasa --model svm --variant rl --without cleaners --output runs/nasa-no-cleaners.csv
python experiments/run_benchmark.py --dataset nasa --model svm --variant rl --cost 0.1 --output runs/nasa-cost-10.csv
python experiments/run_benchmark.py --dataset nasa --model svm --variant rl --paper-input --cost 0.1 --gains consistency \
  --output runs/nasa-cost-10-consistency.csv
python experiments/run_benchmark.py --dataset nasa --model svm --variant rl --rho 0.3 --output runs/nasa-rho-03.csv
python experiments/run_benchmark.py --dataset nasa --model svm --variant rl --without feedback_cleaners --dirty-validation \
  --output runs/nasa-dirty-validation.csv

# Figure 7 (e) to (h)
python experiments/run_scaling.py --dataset skin --tuples 1000000 --variant dp --output runs/skin-1000000.csv

# Section 7.5: the best whole table from built-in repairs, chosen on validation data
python experiments/run_whole_table.py --dataset nasa --model lr --output runs/nasa-lr-whole.csv

# Section 7.2 and Section 7.3
python experiments/run_alternatives.py --dataset flights --model lr --method column --cache-dir data/selection \
  --seeds 3 --trainings 77 77 77 77 77 77 77 100 --output runs/flights-column.csv
python experiments/run_alternatives.py --dataset flights --model svm --method boost --output runs/flights-boost.csv
python experiments/run_gain_check.py --dataset cancer --model gbdt --output runs/cancer-gbdt-gains.csv
```

The datasets are `adult`, `beers`, `cancer`, `flights`, `har`, `hospital`, `factory`, `soccer`, `bike`, `mercedes`, `nasa` and `soil`, and the models are `svm`, `lr`, `gbdt` and `mlp`. With `--paper-input`, `run_benchmark.py` reads the selection problems in `data/selection/` instead of building them from `data/raw/`. Figure 7 (c) uses `--without feedback_cleaners` with `--validation-share` or `--dirty-validation`. These runs take candidates only from the built-in repairs and from the cleaners that use no validation data, and their rules keep the dependencies and constraints without value ranges and value sets.

Run `python experiments/build_problems.py` to rebuild the cached problems after changing the raw inputs. The builder aligns each cleaner output by `index` and includes it only if it covers every training tuple. It fills missing feature values in cleaner outputs with the training column means before standardization. HAR uses the original activity labels for every cleaner.

For column search, `--trainings` takes a shared budget or eight budgets in order, one for each of the three published seeds followed by one for each of the other five divisions. Use `--cache-dir data/selection` for the six tables with published selection problems.

## Baselines

The cleaner outputs in `data/raw/*/cleaners/` were produced with the baseline runners of the [DemandClean repository](https://github.com/qzkinhit/DemandClean), which also holds the prompt, the requests and the responses of the LLM baseline. ActiveClean and Comet ask for clean training values in their original setting. Here `experiments/baselines/automatic_answers.py` lets the automatic cleaner with the highest mean validation score among the cleaners that keep every training tuple and read no clean training data answer these queries, so that only Raha+Baran and RetClean read clean training data. The runners call the following implementations.

| Method | Implementation |
| --- | --- |
| HoloClean | authors' code, https://github.com/HoloClean/holoclean |
| Raha and Baran | authors' code, https://github.com/BigDaMa/raha |
| BoostClean | authors' code (`activedetect`), https://github.com/sjyk/activedetect |
| RetClean | authors' code, https://github.com/qcri/RetClean, with `llama3.1:8b` |
| DiffPrep | authors' code, https://github.com/chu-data-lab/diffprep |
| Learn2Clean | authors' code, https://github.com/LaureBerti/Learn2Clean |
| Diana | authors' code, https://github.com/camillasancricca/diana-repo |
| Saga | `topk_cleaning` of Apache SystemDS 3.2.0 |
| UniClean | code of the UniClean authors |
| ActiveClean, Comet | implementations of the published algorithms, with their queries for clean values answered as described above |
| Horizon | implementation of the published algorithm |
| LLM | Claude Opus 4.8, prompting adapted from Narayan et al. (PVLDB 2022) |
| Mean/Mode, ML-Imputer | scikit-learn imputers |

## Data

The benchmark tables come from [REIN](https://github.com/mohamedyd/rein-benchmark) and UniClean. Flights, Hospital and Soccer are the versions of the [DemandClean repository](https://github.com/qzkinhit/DemandClean). Soccer is a subset of 10,610 of the 200,000 tuples, Flights has an arrival delay class as its target, and the 32 misspelled Condition labels of the dirty Hospital table are replaced by their clean values. The Skin table is available from the [UCI repository](https://archive.ics.uci.edu/dataset/229/skin+segmentation).

The rule files use dependencies and constraints from DemandClean. Numeric bounds come from the clean validation tuples of the published division. An enumerated domain is included only if each observed value occurs at least twice in those tuples.

## License

The code is released under the [MIT License](LICENSE).
