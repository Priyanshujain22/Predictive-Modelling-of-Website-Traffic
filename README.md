# Predictive Modelling and Optimization of Website Traffic

This repository contains the reproducible code and final results for comparing Statistical (`ARIMA`, `SARIMA`, `HoltWinters`, `Prophet`), Machine Learning (`RF`, `XGB`), Deep Learning (`GRU`, `LSTM`), baseline (`Naive`, `SeasonalNaive`), and hybrid forecasting models across three website traffic domains: Wikipedia, Educational, and E-Commerce.

## Repository Structure

- `data/` — Instructions and download links for the three raw datasets (`train_2.csv`, `daily-website-visitors.csv`, `ga_daily.csv`).
- `common/` — Shared data loading, chronological splits, feature engineering, metric computation (`MAE`, `RMSE`, `MAPE`, `R2`), and model walk-forward routines.
- `eda/` — Exploratory data analysis scripts and raw daily traffic figure generator.
- `baseline/` — Pre-tuning baseline model evaluation, aligned Random Forest / XGBoost baselines, equal-weight baseline hybrid, and system environment capture.
- `tuning/` — Coarse hyperparameter search on training data (`run_tuning.py`) and fit-only Random Forest / XGBoost tuning (`tune_trees.py`).
- `final_evaluation/` — Refined tuning, validation predictions, final expanding-window test evaluation, and validation-weighted hybrid construction.
- `analysis/` — Block-wise, Diebold-Mariano, volatility, cohort, multi-step, 30-day projection, permutation importance, E-Commerce spike study, paper figure scripts, and workflow diagram generator.
- `results/` — Saved metrics, predictions, tuning logs, statistical test tables, paper figures (`results/figures/`), and `system_info.txt`.

## Datasets

See [data/README.md](data/README.md) for Kaggle download links and instructions. Place `train_2.csv`, `daily-website-visitors.csv`, and `ga_daily.csv` inside `data/`.

## Environment & Hardware

- Python `3.14.6` (install dependencies via `pip install -r requirements.txt`)
- Hardware used for reported runs (`DA-PROJECT-08`): `Intel(R) Core(TM) i7-14700` (`20` physical cores, `28` logical threads), `31.69 GB` RAM, Windows 11, CPU-only (`no GPU`).

## Reproducibility Note

Statistical, baseline, and tree-based (`RF`, `XGB` with `tree_method='exact'`) models reproduce identically across runs on the same machine. `GRU` and `LSTM` results can differ slightly between runs due to TensorFlow floating-point non-determinism, and `SARIMA` can differ slightly between machines (on Educational, baseline `SARIMA` differed by about `0.1%` in RMSE across two computers on the same data, likely a solver or numerical-library effect). Note: the verification check asserts that the tuning search spaces in code match the saved JSONs rather than re-running the full tuning grid searches.

## Run Order

Run from the repository root in the following order:

```bash
python eda/run_eda.py --dataset all --data-dir data --out-dir results
python eda/make_raw_traffic_figures.py --data-dir data --out-dir results/figures
python baseline/run_baseline.py --dataset all --data-dir data --out-dir results
python tuning/run_tuning.py --dataset all --data-dir data --out-dir results --no-gpu
python tuning/tune_trees.py --data-dir data --out-dir results
python final_evaluation/run_final_evaluation.py --dataset all --stage all --data-dir data --out-dir results --no-gpu
python analysis/run_analysis.py --dataset all --stage all --data-dir data --out-dir results --no-gpu
python analysis/run_spike_study.py --data-dir data --out-dir results --no-gpu
python analysis/make_section7_figures.py --data-dir data --out-dir results
python analysis/make_diagrams.py --out-dir results/figures
```
