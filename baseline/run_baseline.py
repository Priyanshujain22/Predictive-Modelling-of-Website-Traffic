import argparse
import json
import logging
import platform
import random
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.core import compute_metrics, load_dataset, make_sequences, upsert_csv_row

warnings.filterwarnings("ignore")

BASELINE_CONFIGS = {
    "wikipedia": {
        "ARIMA": {"order": (2, 1, 1)},
        "SARIMA": {"order": (1, 1, 1), "seasonal_order": (0, 1, 1, 7)},
        "HoltWinters": {"error": "add", "trend": "add", "seasonal": "add", "seasonal_periods": 7},
        "Prophet": {"changepoint_prior_scale": 0.5, "mode": "multiplicative", "yearly_seasonality": False, "custom_weekly": True},
        "RF": {"n_estimators": 100},
        "XGB": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 5, "tree_method": "exact"},
        "GRU": {"lookback": 30, "epochs": 25, "batch_size": 16, "lr": 0.01, "units": 32, "act": "tanh"},
        "LSTM": {"lookback": 30, "epochs": 25, "batch_size": 16, "lr": 0.01, "units": 32, "act": "tanh"},
        "hybrid_components": ["SARIMA", "XGB", "LSTM"],
    },
    "education": {
        "ARIMA": {"order": (1, 1, 1)},
        "SARIMA": {"order": (1, 1, 1), "seasonal_order": (1, 1, 1, 7), "solver": "nm"},
        "HoltWinters": {"trend": "add", "seasonal": "add", "seasonal_periods": 7},
        "Prophet": {"changepoint_prior_scale": 0.05, "mode": "multiplicative", "yearly_seasonality": "auto", "custom_weekly": False},
        "RF": {"n_estimators": 100},
        "XGB": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 5, "tree_method": "exact"},
        "GRU": {"lookback": 7, "epochs": 20, "batch_size": 16, "lr": 0.001, "units": 50, "act": "relu"},
        "LSTM": {"lookback": 7, "epochs": 20, "batch_size": 16, "lr": 0.001, "units": 50, "act": "relu"},
        "hybrid_components": ["SARIMA", "XGB", "LSTM"],
    },
    "ecommerce": {
        "ARIMA": {"order": (1, 1, 1)},
        "SARIMA": {"order": (1, 1, 1), "seasonal_order": (1, 1, 1, 7)},
        "HoltWinters": {"trend": "add", "seasonal": "add", "seasonal_periods": 7},
        "Prophet": {"changepoint_prior_scale": 0.05, "mode": "additive", "yearly_seasonality": False, "custom_weekly": False},
        "RF": {"n_estimators": 100},
        "XGB": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 6, "tree_method": "exact"},
        "GRU": {"lookback": 30, "epochs": 20, "batch_size": 16, "lr": 0.001, "units": 50, "act": "relu"},
        "LSTM": {"lookback": 30, "epochs": 20, "batch_size": 16, "lr": 0.001, "units": 50, "act": "relu"},
        "hybrid_components": ["SARIMA", "RF", "LSTM"],
    },
}


def write_system_info(out_dir, no_gpu):
    import importlib
    pkgs = ["pandas", "numpy", "scipy", "matplotlib", "seaborn", "statsmodels", "prophet", "cmdstanpy", "scikit-learn", "xgboost", "tensorflow", "keras", "psutil"]
    versions = {}
    for pkg in pkgs:
        mod_name = "sklearn" if pkg == "scikit-learn" else pkg
        try:
            versions[pkg] = importlib.metadata.version(pkg) if hasattr(importlib, "metadata") else importlib.import_module(mod_name).__version__
        except Exception:
            versions[pkg] = "unknown"
    mem_gb = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    lines = [
        f"hostname: {socket.gethostname()}",
        f"cpu_marketing_name: {platform.processor()}",
        f"physical_cores: {psutil.cpu_count(logical=False)}",
        f"logical_threads: {psutil.cpu_count(logical=True)}",
        f"ram_gb: {mem_gb}",
        f"gpu: {'None (no GPU)' if no_gpu else 'auto'}",
        f"os: {platform.platform()}",
        f"python_version: {platform.python_version()}",
        "packages:",
    ]
    for k, v in versions.items():
        lines.append(f"  {k}: {v}")
    out_path = Path(out_dir) / "system_info.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_baseline_dataset(dataset, data_dir, out_dir, force, no_gpu):
    from prophet import Prophet
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    series, train_series, test_series, X_train, y_train, X_test, _ = load_dataset(dataset, data_dir)
    cfg_all = BASELINE_CONFIGS[dataset]
    base_dir = Path(out_dir) / dataset / "baseline"
    pred_dir = base_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    met_path = base_dir / "metrics.csv"
    preds_map = {}

    for model_name in ["ARIMA", "SARIMA", "HoltWinters", "Prophet", "RF", "XGB", "GRU", "LSTM"]:
        p_csv = pred_dir / f"{model_name}.csv"
        if p_csv.exists() and not force:
            preds_map[model_name] = pd.read_csv(p_csv)["prediction"].values.astype(float)
            continue

        cfg = cfg_all[model_name]
        t0 = time.perf_counter()
        if model_name == "ARIMA":
            hist = list(train_series.values.astype(float))
            preds = []
            for obs in test_series.values.astype(float):
                res = ARIMA(hist, order=cfg["order"]).fit()
                preds.append(float(res.forecast(steps=1)[0]))
                hist.append(obs)
        elif model_name == "SARIMA":
            hist = list(train_series.values.astype(float))
            preds = []
            for obs in test_series.values.astype(float):
                if "solver" in cfg:
                    res = ARIMA(hist, order=cfg["order"], seasonal_order=cfg["seasonal_order"], enforce_stationarity=False, enforce_invertibility=False).fit(method="statespace", method_kwargs={"solver": cfg["solver"]})
                else:
                    res = SARIMAX(hist, order=cfg["order"], seasonal_order=cfg["seasonal_order"], enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                preds.append(float(res.forecast(steps=1)[0]))
                hist.append(obs)
        elif model_name == "HoltWinters":
            hist = list(train_series.values.astype(float))
            preds = []
            for obs in test_series.values.astype(float):
                if "error" in cfg:
                    res = ETSModel(hist, error=cfg["error"], trend=cfg["trend"], seasonal=cfg["seasonal"], seasonal_periods=cfg["seasonal_periods"], initialization_method="heuristic").fit(disp=False)
                else:
                    res = ExponentialSmoothing(hist, trend=cfg["trend"], seasonal=cfg["seasonal"], seasonal_periods=cfg["seasonal_periods"]).fit()
                preds.append(float(res.forecast(steps=1)[0]))
                hist.append(obs)
        elif model_name == "Prophet":
            hist_df = pd.DataFrame({"ds": train_series.index, "y": train_series.values})
            eval_df = pd.DataFrame({"ds": test_series.index, "y": test_series.values})
            preds = []
            for i in range(len(eval_df)):
                if cfg["custom_weekly"]:
                    m = Prophet(growth="linear", daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False, changepoint_prior_scale=cfg["changepoint_prior_scale"])
                    m.add_seasonality(name="weekly", period=7, fourier_order=3, mode=cfg["mode"])
                else:
                    m = Prophet(growth="linear", daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=cfg["yearly_seasonality"], changepoint_prior_scale=cfg["changepoint_prior_scale"], seasonality_mode=cfg["mode"])
                m.fit(hist_df)
                preds.append(float(m.predict(eval_df.iloc[[i]][["ds"]])["yhat"].values[0]))
                hist_df = pd.concat([hist_df, eval_df.iloc[[i]]], ignore_index=True)
        elif model_name in ("RF", "XGB"):
            cur_X, cur_y = X_train.copy(), y_train.copy()
            preds = []
            for i in range(len(X_test)):
                if model_name == "RF":
                    mod = RandomForestRegressor(**cfg, random_state=42, n_jobs=-1)
                else:
                    mod = XGBRegressor(**cfg, random_state=42, n_jobs=-1)
                mod.fit(cur_X, cur_y)
                preds.append(float(mod.predict(X_test.iloc[[i]])[0]))
                cur_X = pd.concat([cur_X, X_test.iloc[[i]]])
                cur_y = pd.concat([cur_y, pd.Series([test_series.iloc[i]], index=[test_series.index[i]])])
        else:
            import tensorflow as tf
            from tensorflow.keras.layers import Dense, GRU, LSTM
            from tensorflow.keras.models import Sequential
            if no_gpu:
                try:
                    tf.config.set_visible_devices([], "GPU")
                except Exception:
                    pass
            random.seed(42)
            np.random.seed(42)
            tf.keras.backend.clear_session()
            tf.random.set_seed(42)
            lb = cfg["lookback"]
            scaler = MinMaxScaler(feature_range=(0, 1))
            tr_scaled = scaler.fit_transform(train_series.values.astype(float).reshape(-1, 1))
            X_tr, y_tr = make_sequences(tr_scaled, lb)
            layer_cls = GRU if model_name == "GRU" else LSTM
            if dataset == "wikipedia":
                mod = Sequential([layer_cls(cfg["units"], activation=cfg["act"], input_shape=(lb, 1), return_sequences=False), Dense(16, activation="relu"), Dense(1)])
            else:
                mod = Sequential([layer_cls(cfg["units"], activation=cfg["act"], input_shape=(lb, 1)), Dense(1)])
            mod.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["lr"]), loss="mse")
            mod.fit(X_tr, y_tr, epochs=cfg["epochs"], batch_size=cfg["batch_size"], verbose=0)
            full_sc = np.vstack([tr_scaled[-lb:], scaler.transform(test_series.values.astype(float).reshape(-1, 1))])
            X_te, _ = make_sequences(full_sc, lb)
            preds = scaler.inverse_transform(mod.predict(X_te, verbose=0)).flatten()

        preds_arr = np.asarray(preds, dtype=float)
        preds_map[model_name] = preds_arr
        pd.DataFrame({"date": test_series.index.strftime("%Y-%m-%d"), "actual": test_series.values, "prediction": preds_arr}).to_csv(p_csv, index=False)
        m = compute_metrics(dataset, test_series.values, preds_arr)
        upsert_csv_row(met_path, {"model": model_name, "n_test": len(test_series), **m})
        print(f"baseline {dataset}/{model_name}: RMSE={m['RMSE']:.4f}, time={time.perf_counter()-t0:.2f}s")

    comps = cfg_all["hybrid_components"]
    eq_preds = np.mean(np.column_stack([preds_map[c] for c in comps]), axis=1)
    eq_m = compute_metrics(dataset, test_series.values, eq_preds)
    upsert_csv_row(met_path, {"model": "Hybrid_equal_weights", "n_test": len(test_series), **eq_m})
    pd.DataFrame({"date": test_series.index.strftime("%Y-%m-%d"), "actual": test_series.values, "Hybrid_equal_weights": eq_preds}).to_csv(base_dir / "hybrid_equal_predictions.csv", index=False)
    with open(base_dir / "settings.json", "w", encoding="utf-8") as f:
        json.dump(cfg_all, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikipedia", "education", "ecommerce", "all"], default="all")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    write_system_info(args.out_dir, args.no_gpu)
    targets = ["wikipedia", "education", "ecommerce"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        run_baseline_dataset(ds, args.data_dir, args.out_dir, args.force, args.no_gpu)


if __name__ == "__main__":
    main()
