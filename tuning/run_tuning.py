import argparse
import itertools
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.core import base_metrics, eval_dl_two_seeds, load_dataset


def get_search_spaces(train_series):
    train_span_days = int((train_series.index.max() - train_series.index.min()).days)
    yearly_opts = [False, True] if train_span_days >= 730 else [False]
    hw_configs = []
    for trend in ["add", None]:
        damped_opts = [True, False] if trend == "add" else [False]
        for damped in damped_opts:
            for seasonal in ["add", "mul"]:
                hw_configs.append({"trend": trend, "damped_trend": damped, "seasonal": seasonal, "seasonal_periods": 7})

    return {
        "ARIMA": {"p": [0, 1, 2, 3], "d": [0, 1], "q": [0, 1, 2]},
        "SARIMA": {"p": [0, 1, 2], "d": [0, 1], "q": [0, 1, 2], "P": [0, 1], "D": [0, 1], "Q": [0, 1], "s": 7, "enforce_stationarity": False, "enforce_invertibility": False},
        "HoltWinters": hw_configs,
        "Prophet": {
            "changepoint_prior_scale": [0.01, 0.05, 0.1, 0.5],
            "seasonality_mode": ["additive", "multiplicative"],
            "seasonality_prior_scale": [1, 10],
            "yearly_seasonality": yearly_opts,
            "train_span_days": train_span_days,
        },
        "RF": {
            "n_estimators": [100, 300, 500],
            "max_depth": [5, 10, 20, None],
            "min_samples_leaf": [1, 2, 4],
            "min_samples_split": [2, 10],
            "max_features": [1.0, 0.5],
        },
        "XGB": {
            "n_estimators": [100, 300, 500],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 5, 7],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "tree_method": ["exact"],
        },
        "GRU": {"units": [32, 64], "lookback": [7, 14, 30], "learning_rate": [0.001, 0.01], "epochs": [20, 50], "batch_size": 16, "seeds": [42, 43]},
        "LSTM": {"units": [32, 64], "lookback": [7, 14, 30], "learning_rate": [0.001, 0.01], "epochs": [20, 50], "batch_size": 16, "seeds": [42, 43]},
    }


def eval_arima_sarima(fit_vals, val_vals, order, seasonal_order=None):
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if seasonal_order is None:
        res = ARIMA(fit_vals, order=order).fit()
    else:
        res = SARIMAX(fit_vals, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)

    preds = []
    for obs in val_vals:
        preds.append(float(res.forecast(steps=1)[0]))
        res = res.append([obs], refit=False)
    return base_metrics(val_vals, preds)


def eval_hw_7day(fit_vals, val_vals, cfg):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    history = list(fit_vals)
    preds = []
    idx = 0
    while idx < len(val_vals):
        block = min(7, len(val_vals) - idx)
        mod = ExponentialSmoothing(
            history,
            trend=cfg["trend"],
            damped_trend=cfg["damped_trend"] if cfg["trend"] == "add" else False,
            seasonal=cfg["seasonal"],
            seasonal_periods=cfg["seasonal_periods"],
        )
        res = mod.fit()
        fc = res.forecast(steps=block)
        preds.extend(fc.tolist())
        history.extend(val_vals[idx : idx + block].tolist())
        idx += block
    return base_metrics(val_vals, preds)


def eval_prophet_7day(fit_series, val_series, cfg):
    from prophet import Prophet

    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    history_df = pd.DataFrame({"ds": fit_series.index, "y": fit_series.values})
    val_df = pd.DataFrame({"ds": val_series.index, "y": val_series.values})
    preds = []
    idx = 0
    while idx < len(val_df):
        block = min(7, len(val_df) - idx)
        m = Prophet(
            growth="linear",
            daily_seasonality=False,
            weekly_seasonality=cfg.get("weekly_seasonality", True),
            yearly_seasonality=cfg["yearly_seasonality"],
            changepoint_prior_scale=cfg["changepoint_prior_scale"],
            seasonality_mode=cfg["seasonality_mode"],
            seasonality_prior_scale=cfg["seasonality_prior_scale"],
        )
        m.fit(history_df)
        future = val_df.iloc[idx : idx + block][["ds"]]
        fc = m.predict(future)
        preds.extend(fc["yhat"].values.tolist())
        history_df = pd.concat([history_df, val_df.iloc[idx : idx + block]], ignore_index=True)
        idx += block
    return base_metrics(val_series.values, preds)


def tune_dataset(dataset, selected_models, data_dir, out_dir, force, no_gpu):
    _, train_series, test_series, _, _, _, _ = load_dataset(dataset, data_dir)
    test_start = test_series.index.min()
    assert train_series.index.max() < test_start

    fit_len = int(len(train_series) * 0.80)
    fit_series = train_series.iloc[:fit_len]
    val_series = train_series.iloc[fit_len:]
    assert fit_series.index.max() < val_series.index.min() and val_series.index.max() < test_start

    tune_dir = Path(out_dir) / dataset / "tuning"
    tune_dir.mkdir(parents=True, exist_ok=True)
    spaces = get_search_spaces(train_series)
    with open(tune_dir / "search_spaces.json", "w", encoding="utf-8") as f:
        json.dump(spaces, f, indent=2)

    best_path = tune_dir / "best_settings.json"
    best_all = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else {}

    for model_name in selected_models:
        if model_name in ("RF", "XGB"):
            continue
        search_csv = tune_dir / f"{model_name}_search.csv"
        if search_csv.exists() and not force:
            df_res = pd.read_csv(search_csv)
        else:
            rows = []
            if model_name == "ARIMA":
                for p, d, q in itertools.product(spaces["ARIMA"]["p"], spaces["ARIMA"]["d"], spaces["ARIMA"]["q"]):
                    cfg = {"p": p, "d": d, "q": q}
                    t0 = time.perf_counter()
                    try:
                        m = eval_arima_sarima(fit_series.values.astype(float), val_series.values.astype(float), (p, d, q))
                        rows.append({"config": json.dumps(cfg), **m, "seconds": round(time.perf_counter() - t0, 4), "status": "ok"})
                    except Exception as e:
                        rows.append({"config": json.dumps(cfg), "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan, "seconds": round(time.perf_counter() - t0, 4), "status": f"failed: {e}"})
            elif model_name == "SARIMA":
                sp = spaces["SARIMA"]
                for p, d, q, P, D, Q in itertools.product(sp["p"], sp["d"], sp["q"], sp["P"], sp["D"], sp["Q"]):
                    cfg = {"p": p, "d": d, "q": q, "P": P, "D": D, "Q": Q, "s": 7}
                    t0 = time.perf_counter()
                    try:
                        m = eval_arima_sarima(fit_series.values.astype(float), val_series.values.astype(float), (p, d, q), (P, D, Q, 7))
                        rows.append({"config": json.dumps(cfg), **m, "seconds": round(time.perf_counter() - t0, 4), "status": "ok"})
                    except Exception as e:
                        rows.append({"config": json.dumps(cfg), "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan, "seconds": round(time.perf_counter() - t0, 4), "status": f"failed: {e}"})
            elif model_name == "HoltWinters":
                for cfg in spaces["HoltWinters"]:
                    t0 = time.perf_counter()
                    try:
                        m = eval_hw_7day(fit_series.values.astype(float), val_series.values.astype(float), cfg)
                        rows.append({"config": json.dumps(cfg), **m, "seconds": round(time.perf_counter() - t0, 4), "status": "ok"})
                    except Exception as e:
                        rows.append({"config": json.dumps(cfg), "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan, "seconds": round(time.perf_counter() - t0, 4), "status": f"failed: {e}"})
            elif model_name == "Prophet":
                sp = spaces["Prophet"]
                for cp, sm, sps, ys in itertools.product(sp["changepoint_prior_scale"], sp["seasonality_mode"], sp["seasonality_prior_scale"], sp["yearly_seasonality"]):
                    cfg = {"changepoint_prior_scale": cp, "seasonality_mode": sm, "seasonality_prior_scale": sps, "yearly_seasonality": ys, "weekly_seasonality": True}
                    t0 = time.perf_counter()
                    try:
                        m = eval_prophet_7day(fit_series, val_series, cfg)
                        rows.append({"config": json.dumps(cfg), **m, "seconds": round(time.perf_counter() - t0, 4), "status": "ok"})
                    except Exception as e:
                        rows.append({"config": json.dumps(cfg), "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan, "seconds": round(time.perf_counter() - t0, 4), "status": f"failed: {e}"})
            elif model_name in ("GRU", "LSTM"):
                sp = spaces[model_name]
                for u, lb, lr, ep in itertools.product(sp["units"], sp["lookback"], sp["learning_rate"], sp["epochs"]):
                    cfg = {"units": u, "lookback": lb, "learning_rate": lr, "epochs": ep, "batch_size": 16}
                    t0 = time.perf_counter()
                    try:
                        m = eval_dl_two_seeds(dataset, model_name, fit_series.values.astype(float), val_series.values.astype(float), cfg, no_gpu)
                        rows.append({"config": json.dumps(cfg), **m, "seconds": round(time.perf_counter() - t0, 4), "status": "ok"})
                    except Exception as e:
                        rows.append({"config": json.dumps(cfg), "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan, "seconds": round(time.perf_counter() - t0, 4), "status": f"failed: {e}"})
            df_res = pd.DataFrame(rows)
            df_res.to_csv(search_csv, index=False)

        ok_df = df_res[df_res["status"] == "ok"].dropna(subset=["RMSE"]).sort_values("RMSE", ascending=True)
        best_row = ok_df.iloc[0]
        best_all[model_name] = {
            "best_config": json.loads(best_row["config"]),
            "best_val_RMSE": float(best_row["RMSE"]),
        }
        print(f"coarse tuning {dataset}/{model_name}: RMSE={best_row['RMSE']:.4f}")

    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(best_all, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikipedia", "education", "ecommerce", "all"], default="all")
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    if args.no_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    stat_dl = ["ARIMA", "SARIMA", "HoltWinters", "Prophet", "GRU", "LSTM"]
    selected = [m.strip() for m in args.models.split(",")] if args.models else stat_dl
    targets = ["wikipedia", "education", "ecommerce"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        tune_dataset(ds, selected, args.data_dir, args.out_dir, args.force, args.no_gpu)


if __name__ == "__main__":
    main()
