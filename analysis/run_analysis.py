import argparse
import json
import logging
import os
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.core import (
    ALL_MODELS,
    base_metrics,
    build_ml_features,
    compute_metrics,
    load_dataset,
    walk_forward_dl,
    walk_forward_stat_or_tree,
)

DATASETS = ["wikipedia", "education", "ecommerce"]
BASELINES = ["Naive", "SeasonalNaive"]
HYBRIDS = ["Hybrid_validation_weighted", "Hybrid_equal_weights"]
ALL_FORECASTS = BASELINES + ALL_MODELS + HYBRIDS
SPIKE_DATE = pd.Timestamp("2021-01-31")


def load_saved_test_preds(ds, res_dir):
    out = {}
    tdir = Path(res_dir) / ds / "test_predictions"
    for m in BASELINES + ALL_MODELS:
        df = pd.read_csv(tdir / f"{m}.csv")
        df["date"] = pd.to_datetime(df["date"])
        out[m] = df.set_index("date")[["actual", "prediction"]]
    hyb_df = pd.read_csv(Path(res_dir) / ds / "hybrid_predictions.csv")
    hyb_df["date"] = pd.to_datetime(hyb_df["date"])
    hyb_df = hyb_df.set_index("date")
    for h in HYBRIDS:
        out[h] = pd.DataFrame({"actual": hyb_df["actual"], "prediction": hyb_df[h]}, index=hyb_df.index)
    return out


def a1_blocks(preds_dict, out_dir):
    models = list(preds_dict.keys())
    dates = preds_dict[models[0]].index
    n = len(dates)
    blk_len = n // 5
    bounds = [i * blk_len for i in range(5)] + [n]
    rows = []
    for b in range(5):
        sl = slice(bounds[b], bounds[b + 1])
        for m in models:
            sub = preds_dict[m].iloc[sl]
            met = base_metrics(sub["actual"].values, sub["prediction"].values)
            rows.append({"block": b + 1, "model": m, **met})
    df_blk = pd.DataFrame(rows)
    df_blk["rmse_rank"] = df_blk.groupby("block")["RMSE"].rank(method="min")
    summary = df_blk.groupby("model", as_index=False).agg(
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        MAPE_mean=("MAPE", "mean"), MAPE_std=("MAPE", "std"),
        mean_rank=("rmse_rank", "mean"),
    ).sort_values("mean_rank")
    summary.to_csv(out_dir / "a1_block_summary_test.csv", index=False)


def dm_test_h1(e1, e2, loss="sq"):
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    d = (e1 ** 2 - e2 ** 2) if loss == "sq" else (np.abs(e1) - np.abs(e2))
    n = len(d)
    d_mean = float(np.mean(d))
    var = float(np.mean((d - d_mean) ** 2))
    if var <= 1e-18:
        return 0.0, 1.0
    dm = d_mean / np.sqrt(var / n)
    hln = dm * np.sqrt((n - 1.0) / n)
    p = float(2.0 * stats.t.sf(np.abs(hln), df=n - 1))
    return float(hln), p


def holm_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj


def a2_dm(preds_dict, out_dir, suffix=""):
    errs = {m: preds_dict[m]["actual"].values - preds_dict[m]["prediction"].values for m in ALL_FORECASTS}
    targeted = []
    for loss in ["sq", "abs"]:
        for m in [x for x in ALL_FORECASTS if x != "Hybrid_validation_weighted"]:
            stat, p = dm_test_h1(errs["Hybrid_validation_weighted"], errs[m], loss=loss)
            sign = "Hybrid_validation_weighted" if stat < 0 else m
            targeted.append({"group": "vs_Hybrid_validation_weighted", "m1": "Hybrid_validation_weighted", "m2": m, "loss": loss, "dm_stat": stat, "p_raw": p, "sign": sign})
        for base in BASELINES:
            for m in [x for x in ALL_FORECASTS if x != base]:
                stat, p = dm_test_h1(errs[m], errs[base], loss=loss)
                sign = m if stat < 0 else base
                targeted.append({"group": f"vs_{base}", "m1": m, "m2": base, "loss": loss, "dm_stat": stat, "p_raw": p, "sign": sign})
    pd.DataFrame(targeted).to_csv(out_dir / f"a2_dm_targeted{suffix}.csv", index=False)

    pairs = []
    for i in range(len(ALL_FORECASTS)):
        for j in range(i + 1, len(ALL_FORECASTS)):
            m1, m2 = ALL_FORECASTS[i], ALL_FORECASTS[j]
            stat, p = dm_test_h1(errs[m1], errs[m2], loss="sq")
            sign = m1 if stat < 0 else m2
            pairs.append({"m1": m1, "m2": m2, "dm_stat": stat, "p_raw": p, "sign": sign})
    df_p = pd.DataFrame(pairs)
    df_p["p_holm"] = holm_adjust(df_p["p_raw"].values)
    df_p.to_csv(out_dir / f"a2_dm_pairwise_holm{suffix}.csv", index=False)


def a3_volatility(ds, preds_dict, data_dir, out_dir):
    series, train_series, test_series, _, _, _, _ = load_dataset(ds, data_dir)
    v_all = (series / series.shift(7) - 1.0).abs()
    v_train = v_all.loc[train_series.index].dropna()
    thresh = float(np.percentile(v_train.values, 90))
    v_test = v_all.loc[test_series.index]
    is_vol = v_test.values > thresh

    rows = []
    for m, df in preds_dict.items():
        act, prd = df["actual"].values, df["prediction"].values
        m_vol = base_metrics(act[is_vol], prd[is_vol]) if is_vol.sum() > 0 else {}
        m_nor = base_metrics(act[~is_vol], prd[~is_vol]) if (~is_vol).sum() > 0 else {}
        rows.append({
            "model": m, "threshold_p90": thresh, "n_volatile": int(is_vol.sum()), "n_normal": int((~is_vol).sum()),
            "vol_MAE": m_vol.get("MAE", np.nan), "vol_RMSE": m_vol.get("RMSE", np.nan), "vol_MAPE": m_vol.get("MAPE", np.nan),
            "norm_MAE": m_nor.get("MAE", np.nan), "norm_RMSE": m_nor.get("RMSE", np.nan), "norm_MAPE": m_nor.get("MAPE", np.nan),
            "ratio_RMSE_vol_norm": m_vol.get("RMSE", np.nan) / m_nor.get("RMSE", np.nan) if m_nor.get("RMSE", 0) > 0 else np.nan,
            "ratio_MAE_vol_norm": m_vol.get("MAE", np.nan) / m_nor.get("MAE", np.nan) if m_nor.get("MAE", 0) > 0 else np.nan,
        })
    pd.DataFrame(rows).to_csv(out_dir / "a3_volatility_strata.csv", index=False)


def run_analysis_stage(datasets, data_dir, res_dir):
    for ds in datasets:
        out_dir = Path(res_dir) / ds / "analysis"
        out_dir.mkdir(parents=True, exist_ok=True)
        preds = load_saved_test_preds(ds, res_dir)
        a1_blocks(preds, out_dir)
        a2_dm(preds, out_dir, suffix="")
        a3_volatility(ds, preds, data_dir, out_dir)
        if ds == "ecommerce":
            m3_dates = {SPIKE_DATE + pd.Timedelta(days=d) for d in range(29)}
            preds_ex = {m: df.loc[~df.index.isin(m3_dates)] for m, df in preds.items()}
            a2_dm(preds_ex, out_dir, suffix="_excl_M3")
        print(f"analysis {ds} done")


def run_cohort(data_dir, res_dir, force, no_gpu):
    coh_dir = Path(res_dir) / "wikipedia" / "cohort"
    if (coh_dir / "cohort_comparison.csv").exists() and not force:
        return
    coh_dir.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(Path(data_dir) / "train_2.csv")
    date_cols = [c for c in df_raw.columns if c != "Page"]
    all_tot = df_raw[date_cols].sum(axis=0, skipna=True)
    all_ser = pd.Series(all_tot.values, index=pd.to_datetime(all_tot.index)).sort_index()

    complete_mask = df_raw[date_cols].notna().all(axis=1)
    df_comp = df_raw.loc[complete_mask]
    comp_tot = df_comp[date_cols].sum(axis=0, skipna=True)
    comp_ser = pd.Series(comp_tot.values, index=pd.to_datetime(comp_tot.index)).sort_index()

    split_idx = int(len(comp_ser) * 0.80)
    train_c, test_c = comp_ser.iloc[:split_idx], comp_ser.iloc[split_idx:]
    fit_len = int(len(train_c) * 0.80)
    fit_c, val_c = train_c.iloc[:fit_len], train_c.iloc[fit_len:]

    ml_c = build_ml_features(comp_ser, include_weekend=False)
    t_start = test_c.index.min()
    v_start = val_c.index.min()
    X_tr_c = ml_c.loc[ml_c.index < t_start].drop(columns=["y"])
    y_tr_c = ml_c.loc[ml_c.index < t_start, "y"]
    X_te_c = ml_c.loc[ml_c.index >= t_start].drop(columns=["y"])
    X_fit_c = X_tr_c.loc[X_tr_c.index < v_start]
    y_fit_c = y_tr_c.loc[y_tr_c.index < v_start]
    X_val_c = X_tr_c.loc[X_tr_c.index >= v_start]

    bf = json.loads((Path(res_dir) / "wikipedia" / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    val_preds_c, test_preds_c, met_rows, tim_rows = {}, {}, [], []
    hostname = socket.gethostname()

    for b_name, lag in [("Naive", 1), ("SeasonalNaive", 7)]:
        bp = np.array([comp_ser.iloc[split_idx + i - lag] for i in range(len(test_c))], dtype=float)
        test_preds_c[b_name] = bp
        met_rows.append({"model": b_name, **compute_metrics("wikipedia", test_c.values, bp)})

    for m_name in ALL_MODELS:
        cfg = bf[m_name]["best_config"]
        if m_name in ("GRU", "LSTM"):
            vp, _, _, _, _ = walk_forward_dl("wikipedia", m_name, cfg, fit_c, val_c, seed=42, no_gpu=no_gpu)
            val_preds_c[m_name] = vp
            t0 = time.perf_counter()
            tp, tr_s, pr_s, n_ref, dev = walk_forward_dl("wikipedia", m_name, cfg, train_c, test_c, seed=42, no_gpu=no_gpu)
            tot_s = time.perf_counter() - t0
            test_preds_c[m_name] = tp
            met_rows.append({"model": m_name, **compute_metrics("wikipedia", test_c.values, tp)})
            tim_rows.append({"model": m_name, "train_time_s": tr_s, "predict_time_s": pr_s, "total_time_s": tot_s, "n_refits": n_ref, "device": dev, "hostname": hostname})
        else:
            vp, _, _, _ = walk_forward_stat_or_tree(m_name, cfg, fit_c, val_c, X_fit_c, y_fit_c, X_val_c)
            val_preds_c[m_name] = vp
            t0 = time.perf_counter()
            tp, tr_s, pr_s, n_ref = walk_forward_stat_or_tree(m_name, cfg, train_c, test_c, X_tr_c, y_tr_c, X_te_c)
            tot_s = time.perf_counter() - t0
            test_preds_c[m_name] = tp
            met_rows.append({"model": m_name, **compute_metrics("wikipedia", test_c.values, tp)})
            tim_rows.append({"model": m_name, "train_time_s": tr_s, "predict_time_s": pr_s, "total_time_s": tot_s, "n_refits": n_ref, "device": "CPU", "hostname": hostname})

    pd.DataFrame(met_rows).to_csv(coh_dir / "cohort_test_metrics.csv", index=False)
    pd.DataFrame(tim_rows).to_csv(coh_dir / "cohort_test_timings.csv", index=False)

    main_m = pd.read_csv(Path(res_dir) / "wikipedia" / "test_metrics.csv")
    main_sub = main_m[~main_m["model"].str.contains("_seed")][["model", "RMSE", "R2"]].rename(columns={"RMSE": "A_RMSE", "R2": "A_R2"})
    coh_sub = pd.DataFrame(met_rows)[["model", "RMSE", "R2"]].rename(columns={"RMSE": "B_RMSE", "R2": "B_R2"})
    comp_df = main_sub.merge(coh_sub, on="model", how="inner")
    comp_df.to_csv(coh_dir / "cohort_comparison.csv", index=False)

    r, pval = stats.spearmanr(comp_df["A_RMSE"], comp_df["B_RMSE"])
    with open(coh_dir / "cohort_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "n_total_pages": int(len(df_raw)),
            "n_complete_pages": int(complete_mask.sum()),
            "series_pearson_r": float(np.corrcoef(all_ser.values, comp_ser.values)[0, 1]),
            "rank_spearman_rho": float(r),
            "rank_spearman_p": float(pval),
        }, f, indent=2)
    print("wikipedia cohort done")


def recursive_tree_forecast(mod, hist_vals, future_dates, is_wiki):
    cur = list(hist_vals)
    preds = []
    for d in future_dates:
        row = {}
        if is_wiki:
            for l in [1, 2, 3, 7, 14, 21, 28]:
                row[f"Lag_{l}"] = cur[-l]
            for w in [7, 14, 28]:
                row[f"RollingMean_{w}"] = float(np.mean(cur[-w:]))
                row[f"RollingStd_{w}"] = float(np.std(cur[-w:], ddof=1))
            row["DayOfWeek"] = d.dayofweek
            row["WeekOfYear"] = int(d.isocalendar().week)
            row["Month"] = d.month
            row["Quarter"] = (d.month - 1) // 3 + 1
        else:
            row["DayOfWeek"] = d.dayofweek
            row["Month"] = d.month
            row["Quarter"] = (d.month - 1) // 3 + 1
            row["WeekOfYear"] = int(d.isocalendar().week)
            row["IsWeekend"] = 1 if d.dayofweek in (5, 6) else 0
            for l in [1, 2, 3, 7, 14, 21, 28]:
                row[f"Lag_{l}"] = cur[-l]
            for w in [7, 14, 28]:
                row[f"RollingMean_{w}"] = float(np.mean(cur[-w:]))
                row[f"RollingStd_{w}"] = float(np.std(cur[-w:], ddof=1))
        yhat = float(mod.predict(pd.DataFrame([row]))[0])
        preds.append(yhat)
        cur.append(yhat)
    return np.asarray(preds, dtype=float)


def recursive_dl_forecast(mod, scaler, hist_vals, lb, horizon=30):
    win = list(scaler.transform(np.asarray(hist_vals[-lb:], dtype=float).reshape(-1, 1)).flatten())
    preds_scaled = []
    for _ in range(horizon):
        x_in = np.asarray(win[-lb:], dtype=float).reshape(1, lb, 1)
        yh = float(mod.predict(x_in, verbose=0)[0, 0])
        preds_scaled.append(yh)
        win.append(yh)
    return scaler.inverse_transform(np.asarray(preds_scaled).reshape(-1, 1)).flatten()


def run_multistep(ds, data_dir, res_dir, force, no_gpu):
    ms_dir = Path(res_dir) / ds / "multistep"
    out_summary = ms_dir / ("multistep_summary_excl_M3.csv" if ds == "ecommerce" else "multistep_summary.csv")
    if out_summary.exists() and not force:
        return
    ms_dir.mkdir(parents=True, exist_ok=True)

    from prophet import Prophet
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, GRU, LSTM
    from tensorflow.keras.models import Sequential

    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    if no_gpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

    series, train_series, test_series, X_train, y_train, X_test, y_test = load_dataset(ds, data_dir)
    X_all = pd.concat([X_train, X_test])
    y_all = pd.concat([y_train, y_test])
    bf = json.loads((Path(res_dir) / ds / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    hyb_w = json.loads((Path(res_dir) / ds / "hybrid.json").read_text(encoding="utf-8"))["validation_weighted"]["weights"]

    origins = [o for o in range(0, len(test_series) - 29, 7)]
    n_train = len(train_series)
    long_rows = []

    dl_cache = {}
    for dl_m in ["GRU", "LSTM"]:
        cfg = bf[dl_m]["best_config"]
        lb = cfg["lookback"]
        layer_cls = GRU if dl_m == "GRU" else LSTM
        for b in range(0, len(test_series), 30):
            cur_hist = series.iloc[: n_train + b].values.astype(float).reshape(-1, 1)
            sc = MinMaxScaler((0, 1))
            sc_h = sc.fit_transform(cur_hist)
            X_s = np.array([sc_h[i : i + lb] for i in range(len(sc_h) - lb)])
            y_s = np.array([sc_h[i + lb] for i in range(len(sc_h) - lb)])
            tf.keras.backend.clear_session()
            tf.random.set_seed(42)
            if ds == "wikipedia":
                mod = Sequential([layer_cls(cfg["units"], activation="tanh", input_shape=(lb, 1), return_sequences=False), Dense(16, activation="relu"), Dense(1)])
            else:
                mod = Sequential([layer_cls(cfg["units"], activation="relu", input_shape=(lb, 1)), Dense(1)])
            mod.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]), loss="mse")
            mod.fit(X_s, y_s, epochs=cfg["epochs"], batch_size=cfg.get("batch_size", 16), verbose=0)
            dl_cache[(dl_m, b)] = (mod, sc, lb)

    for o in origins:
        hist_end = n_train + o
        hist_s = series.iloc[:hist_end]
        fut_dates = test_series.index[o : o + 30]
        actuals = test_series.iloc[o : o + 30].values.astype(float)
        orig_str = test_series.index[o].strftime("%Y-%m-%d")
        preds_30 = {}

        preds_30["Naive"] = np.repeat(float(hist_s.iloc[-1]), 30)
        sn_base = hist_s.iloc[-7:].values.astype(float)
        preds_30["SeasonalNaive"] = np.array([sn_base[h % 7] for h in range(30)], dtype=float)

        for m_name in ALL_MODELS:
            cfg = bf[m_name]["best_config"]
            if m_name == "ARIMA":
                fc = ARIMA(hist_s.values.astype(float), order=(cfg["p"], cfg["d"], cfg["q"])).fit().forecast(steps=30)
            elif m_name == "SARIMA":
                fc = SARIMAX(hist_s.values.astype(float), order=(cfg["p"], cfg["d"], cfg["q"]), seasonal_order=(cfg["P"], cfg["D"], cfg["Q"], cfg["s"]), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).forecast(steps=30)
            elif m_name == "HoltWinters":
                fc = ExponentialSmoothing(hist_s.values.astype(float), trend=cfg["trend"], damped_trend=cfg.get("damped_trend", False) if cfg["trend"] == "add" else False, seasonal=cfg["seasonal"], seasonal_periods=cfg["seasonal_periods"]).fit().forecast(steps=30)
            elif m_name == "Prophet":
                hdf = pd.DataFrame({"ds": hist_s.index, "y": hist_s.values})
                pm = Prophet(growth="linear", daily_seasonality=False, weekly_seasonality=cfg.get("weekly_seasonality", True), yearly_seasonality=cfg["yearly_seasonality"], changepoint_prior_scale=cfg["changepoint_prior_scale"], seasonality_mode=cfg["seasonality_mode"], seasonality_prior_scale=cfg["seasonality_prior_scale"]).fit(hdf)
                fc = pm.predict(pd.DataFrame({"ds": fut_dates}))["yhat"].values
            elif m_name in ("RF", "XGB"):
                X_h = X_all.loc[X_all.index < test_series.index[o]]
                y_h = y_all.loc[y_all.index < test_series.index[o]]
                if m_name == "RF":
                    mod = RandomForestRegressor(**cfg, random_state=42, n_jobs=-1).fit(X_h, y_h)
                else:
                    xc = dict(cfg)
                    xc["tree_method"] = "exact"
                    mod = XGBRegressor(**xc, random_state=42, n_jobs=-1).fit(X_h, y_h)
                fc = recursive_tree_forecast(mod, hist_s.values.astype(float), fut_dates, ds == "wikipedia")
            else:
                b_idx = (o // 30) * 30
                mod, sc, lb = dl_cache[(m_name, b_idx)]
                fc = recursive_dl_forecast(mod, sc, hist_s.values.astype(float), lb, 30)
            preds_30[m_name] = np.asarray(fc, dtype=float)

        preds_30["Hybrid"] = sum(hyb_w[c] * preds_30[c] for c in hyb_w)
        for m_name, arr in preds_30.items():
            for h in range(30):
                long_rows.append({"origin": orig_str, "target_date": fut_dates[h].strftime("%Y-%m-%d"), "horizon": h + 1, "model": m_name, "actual": actuals[h], "prediction": arr[h]})

    df_long = pd.DataFrame(long_rows)
    if ds == "ecommerce":
        df_long.to_csv(ms_dir / "multistep_forecasts_long.csv", index=False)
        m3_strs = {(SPIKE_DATE + pd.Timedelta(days=d)).strftime("%Y-%m-%d") for d in range(29)}
        df_use = df_long[~df_long["target_date"].isin(m3_strs)]
    else:
        df_use = df_long

    sum_rows = []
    for (m_name, h), grp in df_use.groupby(["model", "horizon"]):
        met = base_metrics(grp["actual"].values, grp["prediction"].values)
        sum_rows.append({"model": m_name, "horizon": int(h), "n_origins": len(grp), **met})
    df_sum = pd.DataFrame(sum_rows)
    sn = df_sum[df_sum["model"] == "SeasonalNaive"].set_index("horizon")["RMSE"].to_dict()
    df_sum["ratio_to_SeasonalNaive"] = df_sum.apply(lambda r: r["RMSE"] / sn[r["horizon"]] if sn.get(r["horizon"], 0) > 0 else np.nan, axis=1)
    df_sum.to_csv(out_summary, index=False)
    print(f"multistep {ds} done")


def run_project(ds, data_dir, res_dir, force, no_gpu):
    pr_dir = Path(res_dir) / ds / "project"
    if (pr_dir / "projection_30d.csv").exists() and not force:
        return
    pr_dir.mkdir(parents=True, exist_ok=True)

    from prophet import Prophet
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import tensorflow as tf
    from tensorflow.keras.layers import Dense, GRU, LSTM
    from tensorflow.keras.models import Sequential

    logging.getLogger("prophet").setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    if no_gpu:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

    series, _, _, X_train, y_train, X_test, y_test = load_dataset(ds, data_dir)
    X_all, y_all = pd.concat([X_train, X_test]), pd.concat([y_train, y_test])
    bf = json.loads((Path(res_dir) / ds / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    hyb_w = json.loads((Path(res_dir) / ds / "hybrid.json").read_text(encoding="utf-8"))["validation_weighted"]["weights"]

    fut_dates = pd.date_range(start=series.index.max() + pd.Timedelta(days=1), periods=30, freq="D")
    proj = {"date": fut_dates.strftime("%Y-%m-%d")}

    for m_name in ALL_MODELS:
        cfg = bf[m_name]["best_config"]
        if m_name == "ARIMA":
            fc = ARIMA(series.values.astype(float), order=(cfg["p"], cfg["d"], cfg["q"])).fit().forecast(steps=30)
        elif m_name == "SARIMA":
            fc = SARIMAX(series.values.astype(float), order=(cfg["p"], cfg["d"], cfg["q"]), seasonal_order=(cfg["P"], cfg["D"], cfg["Q"], cfg["s"]), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False).forecast(steps=30)
        elif m_name == "HoltWinters":
            fc = ExponentialSmoothing(series.values.astype(float), trend=cfg["trend"], damped_trend=cfg.get("damped_trend", False) if cfg["trend"] == "add" else False, seasonal=cfg["seasonal"], seasonal_periods=cfg["seasonal_periods"]).fit().forecast(steps=30)
        elif m_name == "Prophet":
            hdf = pd.DataFrame({"ds": series.index, "y": series.values})
            pm = Prophet(growth="linear", daily_seasonality=False, weekly_seasonality=cfg.get("weekly_seasonality", True), yearly_seasonality=cfg["yearly_seasonality"], changepoint_prior_scale=cfg["changepoint_prior_scale"], seasonality_mode=cfg["seasonality_mode"], seasonality_prior_scale=cfg["seasonality_prior_scale"]).fit(hdf)
            fc = pm.predict(pd.DataFrame({"ds": fut_dates}))["yhat"].values
        elif m_name in ("RF", "XGB"):
            if m_name == "RF":
                mod = RandomForestRegressor(**cfg, random_state=42, n_jobs=-1).fit(X_all, y_all)
            else:
                xc = dict(cfg)
                xc["tree_method"] = "exact"
                mod = XGBRegressor(**xc, random_state=42, n_jobs=-1).fit(X_all, y_all)
            fc = recursive_tree_forecast(mod, series.values.astype(float), fut_dates, ds == "wikipedia")
        else:
            lb = cfg["lookback"]
            sc = MinMaxScaler((0, 1))
            sc_h = sc.fit_transform(series.values.astype(float).reshape(-1, 1))
            X_s = np.array([sc_h[i : i + lb] for i in range(len(sc_h) - lb)])
            y_s = np.array([sc_h[i + lb] for i in range(len(sc_h) - lb)])
            tf.keras.backend.clear_session()
            tf.random.set_seed(42)
            layer_cls = GRU if m_name == "GRU" else LSTM
            if ds == "wikipedia":
                mod = Sequential([layer_cls(cfg["units"], activation="tanh", input_shape=(lb, 1), return_sequences=False), Dense(16, activation="relu"), Dense(1)])
            else:
                mod = Sequential([layer_cls(cfg["units"], activation="relu", input_shape=(lb, 1)), Dense(1)])
            mod.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]), loss="mse")
            mod.fit(X_s, y_s, epochs=cfg["epochs"], batch_size=cfg.get("batch_size", 16), verbose=0)
            fc = recursive_dl_forecast(mod, sc, series.values.astype(float), lb, 30)
        proj[m_name] = np.asarray(fc, dtype=float)

    proj["Hybrid"] = sum(hyb_w[c] * proj[c] for c in hyb_w)
    pd.DataFrame(proj).to_csv(pr_dir / "projection_30d.csv", index=False)
    print(f"project {ds} done")


def run_importance(ds, data_dir, res_dir, force):
    imp_dir = Path(res_dir) / ds / "importance"
    if (imp_dir / "permutation_importance.csv").exists() and not force:
        return
    imp_dir.mkdir(parents=True, exist_ok=True)

    _, _, _, X_train, y_train, X_test, y_test = load_dataset(ds, data_dir)
    bf = json.loads((Path(res_dir) / ds / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    all_rows = []
    for m_name in ["RF", "XGB"]:
        cfg = bf[m_name]["best_config"]
        if m_name == "RF":
            mod = RandomForestRegressor(**cfg, random_state=42, n_jobs=-1).fit(X_train, y_train)
        else:
            xc = dict(cfg)
            xc["tree_method"] = "exact"
            mod = XGBRegressor(**xc, random_state=42, n_jobs=-1).fit(X_train, y_train)
        pi = permutation_importance(mod, X_test, y_test, n_repeats=20, random_state=42, scoring="neg_root_mean_squared_error", n_jobs=-1)
        df_pi = pd.DataFrame({
            "model": m_name,
            "feature": X_test.columns,
            "delta_RMSE_mean": pi.importances_mean,
            "delta_RMSE_std": pi.importances_std,
        }).sort_values("delta_RMSE_mean", ascending=False)
        all_rows.append(df_pi)
    pd.concat(all_rows, ignore_index=True).to_csv(imp_dir / "permutation_importance.csv", index=False)
    print(f"importance {ds} done")


def run_summary_tables(res_dir):
    res_root = Path(res_dir)
    ag_dir = res_root / "analysis_global"
    ag_dir.mkdir(parents=True, exist_ok=True)

    comp_rows = []
    for ds in DATASETS:
        tm_p = res_root / ds / "test_timings.csv"
        if tm_p.exists():
            df_t = pd.read_csv(tm_p)
            df_t = df_t[~df_t["model"].str.contains("_seed")]
            df_t["dataset"] = ds
            comp_rows.append(df_t)
    if comp_rows:
        pd.concat(comp_rows, ignore_index=True).to_csv(ag_dir / "a5_compute_table.csv", index=False)

    a6_rows = []
    for ds in DATASETS:
        base_p = res_root / ds / "baseline" / "metrics.csv"
        tuned_p = res_root / ds / "test_metrics.csv"
        if not (base_p.exists() and tuned_p.exists()):
            continue
        base_m = pd.read_csv(base_p).set_index("model")
        tuned_m = pd.read_csv(tuned_p).set_index("model")
        for m in ALL_MODELS + ["Hybrid_equal_weights"]:
            if m in base_m.index and m in tuned_m.index:
                b_rmse = float(base_m.loc[m, "RMSE"])
                t_rmse = float(tuned_m.loc[m, "RMSE"])
                a6_rows.append({
                    "dataset": ds,
                    "model": m,
                    "baseline_MAE": float(base_m.loc[m, "MAE"]),
                    "tuned_MAE": float(tuned_m.loc[m, "MAE"]),
                    "baseline_RMSE": b_rmse,
                    "tuned_RMSE": t_rmse,
                    "delta_RMSE": t_rmse - b_rmse,
                    "rmse_improvement_pct": (b_rmse - t_rmse) / b_rmse * 100.0,
                    "baseline_MAPE": float(base_m.loc[m, "MAPE"]),
                    "tuned_MAPE": float(tuned_m.loc[m, "MAPE"]),
                    "baseline_R2": float(base_m.loc[m, "R2"]),
                    "tuned_R2": float(tuned_m.loc[m, "R2"]),
                    "improved": bool(t_rmse < b_rmse),
                })
    if a6_rows:
        pd.DataFrame(a6_rows).to_csv(ag_dir / "a6_tuning_effect_table_aligned.csv", index=False)

    hp_rows = []
    for ds in DATASETS:
        bf_p = res_root / ds / "tuning" / "best_settings_final.json"
        if bf_p.exists():
            bf = json.loads(bf_p.read_text(encoding="utf-8"))
            for m, info in bf.items():
                hp_rows.append({"dataset": ds, "model": m, "best_val_RMSE": info.get("best_val_RMSE"), "best_config": json.dumps(info["best_config"])})
    if hp_rows:
        pd.DataFrame(hp_rows).to_csv(ag_dir / "a7_hyperparameters.csv", index=False)
    print("summary tables done")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikipedia", "education", "ecommerce", "all"], default="all")
    parser.add_argument("--stage", type=str, default="all")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    if args.no_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    stages = ["analysis", "cohort", "multistep", "project", "importance", "summary"] if args.stage == "all" else [s.strip() for s in args.stage.split(",")]

    if "analysis" in stages:
        run_analysis_stage(datasets, args.data_dir, args.out_dir)
    if "cohort" in stages and "wikipedia" in datasets:
        run_cohort(args.data_dir, args.out_dir, args.force, args.no_gpu)
    for ds in datasets:
        if "multistep" in stages:
            run_multistep(ds, args.data_dir, args.out_dir, args.force, args.no_gpu)
        if "project" in stages:
            run_project(ds, args.data_dir, args.out_dir, args.force, args.no_gpu)
        if "importance" in stages:
            run_importance(ds, args.data_dir, args.out_dir, args.force)
    if "summary" in stages:
        run_summary_tables(args.out_dir)


if __name__ == "__main__":
    main()
