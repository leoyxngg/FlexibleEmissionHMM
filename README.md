# Flexible Emission Models for Hidden Markov Models in Finance

This CSCD94 project studies how the choice of emission distribution affects what a hidden Markov model learns about market regimes. The synthetic benchmark compares Gaussian, Gaussian mixture, and two neural spline flow emissions against known states and densities. The empirical experiments compare predictive fit and regime-based trading strategies on the S&P 500 and six other markets.

## Repository map

| Location | Responsibility |
|---|---|
| [`src/flexible_emission_hmm/`](src/flexible_emission_hmm/) | Core HMM implementation, including emissions, inference, and Baum–Welch training |
| [`src/hmmlearn_flow_hmm/`](src/hmmlearn_flow_hmm/) | `hmmlearn` backend for HMMs with neural spline flow emissions |
| [`src/synthetic_data_generation/`](src/synthetic_data_generation/) | Simulates hidden-state sequences and their observations |
| [`src/model_evaluation/`](src/model_evaluation/) | Aligns synthetic state labels, evaluates market forecasts, and implements trading strategies and backtests |
| [`scripts/`](scripts/) | Plans cluster runs, trains models, collects checkpoints, and scores saved fits |
| [`notebooks/`](notebooks/) | Presents experiments and regenerates paper tables and figures. Python modules here support experiment-specific training and evaluation. |
| [`notebooks/sp500/`](notebooks/sp500/) | Local S&P 500 experiments and their benchmark scripts |
| [`data/`](data/) | Raw and processed market inputs, synthetic datasets, and saved experiment artifacts |
| `cluster_runs/` | Local run plans, receipts, checkpoints, and evaluation tables. Git ignores this directory. |
| [`output/`](output/) | Paper figure exports and GMM component-validation code and results |
| [`tests/`](tests/) | Regression checks for model training, evaluation, and S&P 500 benchmark behavior |
| [`reports/`](reports/), [`docs/`](docs/), [`leo_slides/`](leo_slides/) | Project reports, research notes and references, and weekly slides |

## Setup

From the repository root, use [uv](https://docs.astral.sh/uv/) to create the Python 3.10 environment. Select its `.venv` interpreter when opening the notebooks.

```sh
uv sync --locked
uv run --no-sync python -m unittest discover -s tests -v
```

For the neural spline flow experiments, install the additional dependencies with `uv sync --locked --extra flows`.

## Synthetic experiments

### Train and collect the fits

The workflow is **prepare data → plan the run → train → collect checkpoints → evaluate held-out data → display tables and figures**.

| Run | Training and evaluation code | Saved results |
|---|---|---|
| Original four-model benchmark | [`hmm_cluster.py`](scripts/hmm_cluster.py) handles data preparation, planning, workers, and collection. [`hmm_cluster_experiment.py`](notebooks/hmm_cluster_experiment.py) implements the per-start fit and calls [`nf_hmmlearn_comparison.py`](notebooks/nf_hmmlearn_comparison.py) for the flow models. [`evaluate_hmm_cluster.py`](scripts/evaluate_hmm_cluster.py) scores the fitted models. | `cluster_runs/hmm_100x100/comparison/` |
| Tuned Gaussian mixture benchmark | [`tune_hmmlearn.py`](output/gmm_component_validation/tune_hmmlearn.py) selects the mixture counts. [`hmmlearn_gmm_benchmark.py`](scripts/hmmlearn_gmm_benchmark.py) trains the selected models, and [`evaluate_hmmlearn_gmm.py`](scripts/evaluate_hmmlearn_gmm.py) collects the held-out scores. | `cluster_runs/hmmlearn_gmm_100x100/comparison/` |
| GMM timing replay | [`hmmlearn_gmm_benchmark.py`](scripts/hmmlearn_gmm_benchmark.py) with `--timing` measures cumulative fitting time across initializations. | `cluster_runs/hmmlearn_gmm_timing_100x100/timing_summary.csv` |
| Native Gaussian benchmark | [`hmmlearn_ghmm_benchmark.py`](scripts/hmmlearn_ghmm_benchmark.py) runs the jobs, [`hmmlearn_ghmm_model.py`](scripts/hmmlearn_ghmm_model.py) fits the models, and [`evaluate_hmmlearn_ghmm.py`](scripts/evaluate_hmmlearn_ghmm.py) collects and scores them. | `cluster_runs/hmmlearn_ghmm_100x100/comparison/` |

[`flow_cluster.py`](scripts/flow_cluster.py) provides shared cluster submission and checkpoint collection. Each rerun's `submission.json` records the job paths used to locate its `out/fits.json` files, which can live outside the checkout. For an exact replay, use the staged code and files in the run payload.

### Read the results

| Start here | Use it for |
|---|---|
| [Full synthetic benchmark](notebooks/synthetic_full_experiment.ipynb) | Comparing predictive likelihood, emission recovery, and regime detection across the four models |
| [Synthetic paper tables](notebooks/paper_tables_synthetic.ipynb) | Recomputing the reported benchmark, restart, noise, and settings tables from saved results |
| [GMM component selection](notebooks/hyp_gmm_reselection.ipynb) | Reviewing the validation-selected mixture counts and the tuned GMM rerun |
| [Paper density plots and timing](notebooks/paper_plots_synthetic.ipynb) | Plotting true and fitted emission densities and recomputing the fitting-time table |
| [Student-t diagnosis](notebooks/paper_t_diagnosis_synthetic.ipynb) | Computing extreme-observation classification and transition summaries |

The notebooks store the rendered tables and regenerate them from the saved files under `cluster_runs/` and `data/synthetic/` and the component counts under `output/gmm_component_validation/`.

## Empirical market experiments

The [S&P 500 notebooks](notebooks/sp500/) document the earlier regime and trading experiments in this checkout. The `hmmflow` branch contains [backtest](https://github.com/leoyxngg/FlexibleEmissionHMM/blob/f50a792274f03a66182fc46dd44f6afd702d1094/notebooks/sp500/run_backtest.py) and [held-out scoring](https://github.com/leoyxngg/FlexibleEmissionHMM/blob/f50a792274f03a66182fc46dd44f6afd702d1094/notebooks/sp500/run_heldout.py) runners related to the final report. On `cleanup`, [`run_paper_regime.py`](https://github.com/leoyxngg/FlexibleEmissionHMM/blob/09503ca07e4425bd493551f330bf37f795bfa40c/notebooks/sp500/run_paper_regime.py) produces the fits used by the [2004–2013 GMM component sweep notebook](https://github.com/leoyxngg/FlexibleEmissionHMM/blob/09503ca07e4425bd493551f330bf37f795bfa40c/notebooks/sp500/gmm_sweep.ipynb). Reproducing the full seven-market comparison requires the corresponding market inputs and saved run results.

The S&P 500 price series used by the local notebooks is in [`data/processed/`](data/processed/). The [preprocessing notebook](notebooks/data_preprocess.ipynb) reads the raw index data from [CRSP through WRDS](https://wrds-www.wharton.upenn.edu/pages/get-data/center-research-security-prices-crsp/annual-update/index-version-2/daily-index-and-portfolios-on-sp-500/).
