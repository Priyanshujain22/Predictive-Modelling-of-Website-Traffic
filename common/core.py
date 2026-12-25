import logging
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

random.seed(42)
np.random.seed(42)

ALL_MODELS = ["ARIMA", "SARIMA", "HoltWinters", "Prophet", "RF", "XGB", "GRU", "LSTM"]
REFINED_MODELS = ["RF", "XGB", "GRU", "LSTM"]
DL_SEEDS = [42, 43, 44, 45, 46]
OUTLIER_THRESHOLD = 2500


def base_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAPE": float(np.mean(np.abs((actual - predicted) / actual)) * 100.0),
        "R2": float(r2_score(actual, predicted)),
    }


def compute_metrics(dataset, actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    m = base_metrics(actual, predicted)
    m["min_actual"] = float(np.min(actual))
    m["n_nonpositive_actual"] = int(np.sum(actual <= 0))
    if dataset == "ecommerce":
        mask = actual < OUTLIER_THRESHOLD
        rob = base_metrics(actual[mask], predicted[mask])
        m["robust_n_test"] = int(np.sum(mask))
        for k, v in rob.items():
            m[f"robust_{k}"] = v
    return m


def upsert_csv_row(csv_path, row_dict, key_col="model"):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        df_existing = pd.read_csv(csv_path)
        df_existing = df_existing[df_existing[key_col] != row_dict[key_col]]
        df_new = pd.concat([df_existing, pd.DataFrame([row_dict])], ignore_index=True)
    else:
        df_new = pd.DataFrame([row_dict])
    df_new.to_csv(csv_path, index=False)


def build_ml_features(series, include_weekend=False):
    ml_df = pd.DataFrame({"y": series})
    if include_weekend:
        ml_df["DayOfWeek"] = ml_df.index.dayofweek
        ml_df["Month"] = ml_df.index.month
        ml_df["Quarter"] = ml_df.index.quarter
        ml_df["WeekOfYear"] = ml_df.index.isocalendar().week.astype(int)
        ml_df["IsWeekend"] = ml_df["DayOfWeek"].isin([5, 6]).astype(int)
        for lag in [1, 2, 3, 7, 14, 21, 28]:
            ml_df[f"Lag_{lag}"] = ml_df["y"].shift(lag)
        for w in [7, 14, 28]:
            ml_df[f"RollingMean_{w}"] = ml_df["y"].shift(1).rolling(window=w).mean()
            ml_df[f"RollingStd_{w}"] = ml_df["y"].shift(1).rolling(window=w).std()
    else:
        for lag in [1, 2, 3, 7, 14, 21, 28]:
            ml_df[f"Lag_{lag}"] = ml_df["y"].shift(lag)
        for w in [7, 14, 28]:
            ml_df[f"RollingMean_{w}"] = ml_df["y"].shift(1).rolling(window=w).mean()
            ml_df[f"RollingStd_{w}"] = ml_df["y"].shift(1).rolling(window=w).std()
        ml_df["DayOfWeek"] = ml_df.index.dayofweek
        ml_df["WeekOfYear"] = ml_df.index.isocalendar().week.astype(int)
        ml_df["Month"] = ml_df.index.month
        ml_df["Quarter"] = ml_df.index.quarter
    return ml_df.dropna()


def load_dataset(dataset, data_dir):
    data_dir = Path(data_dir)
    if dataset == "wikipedia":
        df = pd.read_csv(data_dir / "train_2.csv")
        tot = df.drop(columns=["Page"]).sum(axis=0, skipna=True)
        mdf = pd.DataFrame({"Date": pd.to_datetime(tot.index), "y": tot.values}).sort_values("Date").reset_index(drop=True)
        series = mdf.set_index("Date")["y"]
        split_idx = int(len(series) * 0.80)
        assert split_idx == 642 and len(series) - split_idx == 161
        train_series, test_series = series.iloc[:split_idx], series.iloc[split_idx:]
        ml_df = build_ml_features(series, include_weekend=False)
    elif dataset == "education":
        df = pd.read_csv(data_dir / "daily-website-visitors.csv")
        df.columns = df.columns.str.strip()
        df["Page.Loads"] = df["Page.Loads"].astype(str).str.replace(",", "").astype(int)
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        df = df.sort_values("Date").reset_index(drop=True).set_index("Date")
        series = df["Page.Loads"]
        split_idx = int(len(series) * 0.80)
        train_series, test_series = series.iloc[:split_idx], series.iloc[split_idx:]
        assert len(test_series) == 434 and test_series.index.min() == pd.Timestamp("2019-06-13")
        ml_df = build_ml_features(series, include_weekend=True)
    elif dataset == "ecommerce":
        df = pd.read_csv(data_dir / "ga_daily.csv")
        df.columns = df.columns.str.strip()
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
        df = df.sort_values("date").reset_index(drop=True).set_index("date")
        series = df["sessions"]
        split_idx = int(len(series) * 0.80)
        train_series, test_series = series.iloc[:split_idx], series.iloc[split_idx:]
        assert len(train_series) == 1506 and len(test_series) == 377
        ml_df = build_ml_features(series, include_weekend=True)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    test_start = test_series.index.min()
    X_train = ml_df.loc[ml_df.index < test_start].drop(columns=["y"])
    y_train = ml_df.loc[ml_df.index < test_start, "y"]
    X_test = ml_df.loc[ml_df.index >= test_start].drop(columns=["y"])
    y_test = ml_df.loc[ml_df.index >= test_start, "y"]
    assert X_test.index.equals(test_series.index)
    assert X_train.index.max() < test_start and train_series.index.max() < test_start
    return series, train_series, test_series, X_train, y_train, X_test, y_test


def make_sequences(arr, window):
    X_s, y_s = [], []
    for i in range(len(arr) - window):
        X_s.append(arr[i : i + window])
        y_s.append(arr[i + window])
    return np.array(X_s), np.array(y_s)


def eval_dl_two_seeds(dataset, model_name, fit_vals, val_vals, cfg, no_gpu):
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, GRU, LSTM
    from tensorflow.keras.models import Sequential

    if no_gpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

    lb = cfg["lookback"]
    scaler = MinMaxScaler(feature_range=(0, 1))
    fit_scaled = scaler.fit_transform(fit_vals.reshape(-1, 1))
    val_inputs = np.vstack((fit_scaled[-lb:], scaler.transform(val_vals.reshape(-1, 1))))
    X_f, y_f = make_sequences(fit_scaled, lb)
    X_v, _ = make_sequences(val_inputs, lb)
    layer_cls = GRU if model_name == "GRU" else LSTM
    seed_metrics = []
    for seed in [42, 43]:
        tf.keras.backend.clear_session()
        tf.random.set_seed(seed)
        if dataset == "wikipedia":
            mod = Sequential([layer_cls(cfg["units"], activation="tanh", input_shape=(lb, 1), return_sequences=False), Dense(16, activation="relu"), Dense(1)])
        else:
            mod = Sequential([layer_cls(cfg["units"], activation="relu", input_shape=(lb, 1)), Dense(1)])
        mod.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]), loss="mse")
        mod.fit(X_f, y_f, epochs=cfg["epochs"], batch_size=16, verbose=0)
        preds = scaler.inverse_transform(mod.predict(X_v, verbose=0)).flatten()
        seed_metrics.append(base_metrics(val_vals, preds))
    return {k: float(np.mean([sm[k] for sm in seed_metrics])) for k in ["RMSE", "MAE", "MAPE", "R2"]}


def walk_forward_stat_or_tree(model_name, cfg, hist_series, eval_series, X_hist=None, y_hist=None, X_eval=None):
    from prophet import Prophet
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    preds = []
    train_s, pred_s, n_refits = 0.0, 0.0, 0

    if model_name in ("ARIMA", "SARIMA", "HoltWinters"):
        history = list(hist_series.values.astype(float))
        for obs in eval_series.values.astype(float):
            t0 = time.perf_counter()
            if model_name == "ARIMA":
                res = ARIMA(history, order=(cfg["p"], cfg["d"], cfg["q"])).fit()
            elif model_name == "SARIMA":
                res = SARIMAX(history, order=(cfg["p"], cfg["d"], cfg["q"]), seasonal_order=(cfg["P"], cfg["D"], cfg["Q"], cfg["s"]), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
            else:
                res = ExponentialSmoothing(history, trend=cfg["trend"], damped_trend=cfg.get("damped_trend", False) if cfg["trend"] == "add" else False, seasonal=cfg["seasonal"], seasonal_periods=cfg["seasonal_periods"]).fit()
            train_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            yhat = float(res.forecast(steps=1)[0])
            pred_s += time.perf_counter() - t1
            preds.append(yhat)
            history.append(obs)
            n_refits += 1

    elif model_name == "Prophet":
        hist_df = pd.DataFrame({"ds": hist_series.index, "y": hist_series.values})
        eval_df = pd.DataFrame({"ds": eval_series.index, "y": eval_series.values})
        for i in range(len(eval_df)):
            t0 = time.perf_counter()
            m = Prophet(
                growth="linear",
                daily_seasonality=False,
                weekly_seasonality=cfg.get("weekly_seasonality", True),
                yearly_seasonality=cfg["yearly_seasonality"],
                changepoint_prior_scale=cfg["changepoint_prior_scale"],
                seasonality_mode=cfg["seasonality_mode"],
                seasonality_prior_scale=cfg["seasonality_prior_scale"],
            )
            m.fit(hist_df)
            train_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            yhat = float(m.predict(eval_df.iloc[[i]][["ds"]])["yhat"].values[0])
            pred_s += time.perf_counter() - t1
            preds.append(yhat)
            hist_df = pd.concat([hist_df, eval_df.iloc[[i]]], ignore_index=True)
            n_refits += 1

    elif model_name in ("RF", "XGB"):
        cur_X, cur_y = X_hist.copy(), y_hist.copy()
        for i in range(len(X_eval)):
            t0 = time.perf_counter()
            if model_name == "RF":
                mod = RandomForestRegressor(**cfg, random_state=42, n_jobs=-1)
            else:
                xgb_cfg = dict(cfg)
                xgb_cfg["tree_method"] = "exact"
                mod = XGBRegressor(**xgb_cfg, random_state=42, n_jobs=-1)
            mod.fit(cur_X, cur_y)
            train_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            yhat = float(mod.predict(X_eval.iloc[[i]])[0])
            pred_s += time.perf_counter() - t1
            preds.append(yhat)
            cur_X = pd.concat([cur_X, X_eval.iloc[[i]]])
            cur_y = pd.concat([cur_y, pd.Series([eval_series.iloc[i]], index=[eval_series.index[i]])])
            n_refits += 1

    return np.asarray(preds, dtype=float), train_s, pred_s, n_refits


def walk_forward_dl(dataset, model_name, cfg, hist_series, eval_series, seed, no_gpu):
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, GRU, LSTM
    from tensorflow.keras.models import Sequential

    if no_gpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
    gpus = tf.config.list_physical_devices("GPU")
    device_str = "CPU" if no_gpu or not gpus else f"GPU ({', '.join(g.name for g in gpus)})"

    lb = cfg["lookback"]
    full_vals = np.concatenate([hist_series.values.astype(float), eval_series.values.astype(float)])
    n_hist = len(hist_series)
    preds = []
    train_s, pred_s, n_refits = 0.0, 0.0, 0
    layer_cls = GRU if model_name == "GRU" else LSTM
    scaler, mod = None, None

    for t in range(len(eval_series)):
        if t % 30 == 0:
            t0 = time.perf_counter()
            cur_hist = full_vals[: n_hist + t].reshape(-1, 1)
            scaler = MinMaxScaler(feature_range=(0, 1))
            hist_scaled = scaler.fit_transform(cur_hist)
            X_tr, y_tr = make_sequences(hist_scaled, lb)
            tf.keras.backend.clear_session()
            tf.random.set_seed(seed)
            if dataset == "wikipedia":
                mod = Sequential([layer_cls(cfg["units"], activation="tanh", input_shape=(lb, 1), return_sequences=False), Dense(16, activation="relu"), Dense(1)])
            else:
                mod = Sequential([layer_cls(cfg["units"], activation="relu", input_shape=(lb, 1)), Dense(1)])
            mod.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]), loss="mse")
            mod.fit(X_tr, y_tr, epochs=cfg["epochs"], batch_size=cfg.get("batch_size", 16), verbose=0)
            train_s += time.perf_counter() - t0
            n_refits += 1

        t1 = time.perf_counter()
        raw_win = full_vals[n_hist + t - lb : n_hist + t].reshape(-1, 1)
        scaled_win = scaler.transform(raw_win).reshape(1, lb, 1)
        yhat_scaled = mod.predict(scaled_win, verbose=0)
        yhat = float(scaler.inverse_transform(yhat_scaled)[0, 0])
        pred_s += time.perf_counter() - t1
        preds.append(yhat)

    return np.asarray(preds, dtype=float), train_s, pred_s, n_refits, device_str
