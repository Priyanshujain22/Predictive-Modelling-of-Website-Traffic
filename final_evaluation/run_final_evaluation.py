import argparse
import itertools
import json
import os
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.core import (
    ALL_MODELS,
    DL_SEEDS,
    compute_metrics,
    eval_dl_two_seeds,
    load_dataset,
    upsert_csv_row,
    walk_forward_dl,
    walk_forward_stat_or_tree,
)


def run_refine_dl(dataset, selected_models, data_dir, out_dir, force, no_gpu):
    _, train_series, test_series, _, _, _, _ = load_dataset(dataset, data_dir)
    test_start = test_series.index.min()
    assert train_series.index.max() < test_start

    tune_dir = Path(out_dir) / dataset / "tuning"
    coarse_path = tune_dir / "best_settings.json"
    assert coarse_path.exists()
    coarse_best = json.loads(coarse_path.read_text(encoding="utf-8"))

    fit_len = int(len(train_series) * 0.80)
    fit_series = train_series.iloc[:fit_len]
    val_series = train_series.iloc[fit_len:]

    refined_spaces = {
        "XGB": {"n_estimators": [300, 500, 800], "learning_rate": [0.01, 0.02, 0.03], "max_depth": [2, 3, 4], "subsample": [0.8, 1.0], "colsample_bytree": [0.8, 1.0], "tree_method": ["exact"]},
        "RF": {"n_estimators": [300, 500, 800], "max_depth": [10, 20, 30, None], "min_samples_leaf": [1, 2, 4], "min_samples_split": [2, 5, 10], "max_features": [0.33, 0.5, 1.0]},
        "GRU": {"units": [32, 64, 128], "learning_rate": [0.003, 0.01], "epochs": [50, 100], "batch_size": 16, "seeds": [42, 43]},
        "LSTM": {"units": [32, 64, 128], "learning_rate": [0.003, 0.01], "epochs": [50, 100], "batch_size": 16, "seeds": [42, 43]},
    }
    with open(tune_dir / "search_spaces_refined.json", "w", encoding="utf-8") as f:
        json.dump(refined_spaces, f, indent=2)

    final_path = tune_dir / "best_settings_final.json"
    final_best = json.loads(final_path.read_text(encoding="utf-8")) if final_path.exists() else {}

    for model_name in selected_models:
        if model_name in ("RF", "XGB"):
            assert model_name in final_best
            continue
        if model_name not in ("GRU", "LSTM"):
            final_best[model_name] = {
                "winning_stage": "coarse",
                "best_config": coarse_best[model_name]["best_config"],
                "best_val_RMSE": coarse_best[model_name]["best_val_RMSE"],
                "coarse_best_val_RMSE": coarse_best[model_name]["best_val_RMSE"],
                "refined_best_val_RMSE": None,
            }
            continue

        ref_csv = tune_dir / f"{model_name}_search_refined.csv"
        if ref_csv.exists() and not force:
            df_ref = pd.read_csv(ref_csv)
        else:
            coarse_lb = coarse_best[model_name]["best_config"]["lookback"]
            sp = refined_spaces[model_name]
            rows = []
            for u, lr, ep in itertools.product(sp["units"], sp["learning_rate"], sp["epochs"]):
                cfg = {"units": u, "lookback": coarse_lb, "learning_rate": lr, "epochs": ep, "batch_size": 16}
                t0 = time.perf_counter()
                try:
                    m = eval_dl_two_seeds(dataset, model_name, fit_series.values.astype(float), val_series.values.astype(float), cfg, no_gpu)
                    rows.append({"config": json.dumps(cfg), **m, "seconds": round(time.perf_counter() - t0, 4), "status": "ok"})
                except Exception as e:
                    rows.append({"config": json.dumps(cfg), "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan, "seconds": round(time.perf_counter() - t0, 4), "status": f"failed: {e}"})
            df_ref = pd.DataFrame(rows)
            df_ref.to_csv(ref_csv, index=False)

        ok_ref = df_ref[df_ref["status"] == "ok"].dropna(subset=["RMSE"]).sort_values("RMSE", ascending=True)
        ref_rmse = float(ok_ref.iloc[0]["RMSE"]) if not ok_ref.empty else float("inf")
        ref_cfg = json.loads(ok_ref.iloc[0]["config"]) if not ok_ref.empty else None
        c_rmse = float(coarse_best[model_name]["best_val_RMSE"])
        c_cfg = coarse_best[model_name]["best_config"]

        if ref_rmse < c_rmse:
            win_stage, win_cfg, win_rmse = "refined", ref_cfg, ref_rmse
        else:
            win_stage, win_cfg, win_rmse = "coarse", c_cfg, c_rmse

        final_best[model_name] = {
            "winning_stage": win_stage,
            "best_config": win_cfg,
            "best_val_RMSE": win_rmse,
            "coarse_best_val_RMSE": c_rmse,
            "refined_best_val_RMSE": ref_rmse,
        }
        print(f"refine {dataset}/{model_name}: coarse={c_rmse:.4f}, refined={ref_rmse:.4f} -> {win_stage}")

    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(final_best, f, indent=2)


def run_val(dataset, selected_models, data_dir, out_dir, force, no_gpu):
    _, train_series, test_series, X_train, y_train, _, _ = load_dataset(dataset, data_dir)
    test_start = test_series.index.min()
    fit_len = int(len(train_series) * 0.80)
    fit_series = train_series.iloc[:fit_len]
    val_series = train_series.iloc[fit_len:]
    val_start = val_series.index.min()
    assert val_series.index.max() < test_start

    X_fit = X_train.loc[X_train.index < val_start]
    y_fit = y_train.loc[y_train.index < val_start]
    X_val = X_train.loc[X_train.index >= val_start]
    assert X_val.index.equals(val_series.index)

    out_root = Path(out_dir)
    best_final = json.loads((out_root / dataset / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    val_dir = out_root / dataset / "validation_predictions"
    val_dir.mkdir(parents=True, exist_ok=True)
    met_path = out_root / dataset / "validation_metrics.csv"

    for model_name in selected_models:
        out_csv = val_dir / f"{model_name}.csv"
        if out_csv.exists() and not force:
            continue
        cfg = best_final[model_name]["best_config"]
        if model_name in ("GRU", "LSTM"):
            preds, _, _, _, _ = walk_forward_dl(dataset, model_name, cfg, fit_series, val_series, seed=42, no_gpu=no_gpu)
        else:
            preds, _, _, _ = walk_forward_stat_or_tree(model_name, cfg, fit_series, val_series, X_fit, y_fit, X_val)
        pd.DataFrame({"date": val_series.index.strftime("%Y-%m-%d"), "actual": val_series.values, "prediction": preds}).to_csv(out_csv, index=False)
        m = compute_metrics(dataset, val_series.values, preds)
        upsert_csv_row(met_path, {"model": model_name, "val_start": val_series.index.min().strftime("%Y-%m-%d"), "val_end": val_series.index.max().strftime("%Y-%m-%d"), "n_val": len(val_series), **m})
        print(f"val {dataset}/{model_name}: RMSE={m['RMSE']:.4f}")


def run_test(dataset, selected_models, data_dir, out_dir, force, no_gpu):
    series, train_series, test_series, X_train, y_train, X_test, _ = load_dataset(dataset, data_dir)
    out_root = Path(out_dir)
    best_final = json.loads((out_root / dataset / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    test_dir = out_root / dataset / "test_predictions"
    test_dir.mkdir(parents=True, exist_ok=True)
    met_path = out_root / dataset / "test_metrics.csv"
    tim_path = out_root / dataset / "test_timings.csv"
    hostname = socket.gethostname()

    t_start = test_series.index.min().strftime("%Y-%m-%d")
    t_end = test_series.index.max().strftime("%Y-%m-%d")
    n_train = len(train_series)

    for b_name, lag in [("Naive", 1), ("SeasonalNaive", 7)]:
        b_csv = test_dir / f"{b_name}.csv"
        if not b_csv.exists() or force:
            b_preds = np.array([series.iloc[n_train + i - lag] for i in range(len(test_series))], dtype=float)
            pd.DataFrame({"date": test_series.index.strftime("%Y-%m-%d"), "actual": test_series.values, "prediction": b_preds}).to_csv(b_csv, index=False)
            m = compute_metrics(dataset, test_series.values, b_preds)
            upsert_csv_row(met_path, {"model": b_name, "test_start": t_start, "test_end": t_end, "n_test": len(test_series), **m})

    for model_name in selected_models:
        cfg = best_final[model_name]["best_config"]
        if model_name in ("GRU", "LSTM"):
            for seed in DL_SEEDS:
                out_csv = test_dir / (f"{model_name}.csv" if seed == 42 else f"{model_name}_seed{seed}.csv")
                m_key = model_name if seed == 42 else f"{model_name}_seed{seed}"
                if out_csv.exists() and not force:
                    continue
                t0 = time.perf_counter()
                preds, tr_s, pr_s, n_ref, dev = walk_forward_dl(dataset, model_name, cfg, train_series, test_series, seed=seed, no_gpu=no_gpu)
                tot_s = time.perf_counter() - t0
                pd.DataFrame({"date": test_series.index.strftime("%Y-%m-%d"), "actual": test_series.values, "prediction": preds}).to_csv(out_csv, index=False)
                m = compute_metrics(dataset, test_series.values, preds)
                upsert_csv_row(met_path, {"model": m_key, "test_start": t_start, "test_end": t_end, "n_test": len(test_series), **m})
                upsert_csv_row(tim_path, {"model": m_key, "train_time_s": round(tr_s, 6), "predict_time_s": round(pr_s, 6), "total_time_s": round(tot_s, 6), "n_refits": n_ref, "device": dev, "hostname": hostname})
                print(f"test {dataset}/{m_key}: RMSE={m['RMSE']:.4f}")
        else:
            out_csv = test_dir / f"{model_name}.csv"
            if out_csv.exists() and not force:
                continue
            t0 = time.perf_counter()
            preds, tr_s, pr_s, n_ref = walk_forward_stat_or_tree(model_name, cfg, train_series, test_series, X_train, y_train, X_test)
            tot_s = time.perf_counter() - t0
            pd.DataFrame({"date": test_series.index.strftime("%Y-%m-%d"), "actual": test_series.values, "prediction": preds}).to_csv(out_csv, index=False)
            m = compute_metrics(dataset, test_series.values, preds)
            upsert_csv_row(met_path, {"model": model_name, "test_start": t_start, "test_end": t_end, "n_test": len(test_series), **m})
            upsert_csv_row(tim_path, {"model": model_name, "train_time_s": round(tr_s, 6), "predict_time_s": round(pr_s, 6), "total_time_s": round(tot_s, 6), "n_refits": n_ref, "device": "CPU", "hostname": hostname})
            print(f"test {dataset}/{model_name}: RMSE={m['RMSE']:.4f}")


def run_hybrid(dataset, out_dir):
    ds_dir = Path(out_dir) / dataset
    val_dir = ds_dir / "validation_predictions"
    test_dir = ds_dir / "test_predictions"
    val_met = pd.read_csv(ds_dir / "validation_metrics.csv")

    families = {
        "statistical": ["ARIMA", "SARIMA", "HoltWinters", "Prophet"],
        "ml": ["RF", "XGB"],
        "deep": ["GRU", "LSTM"],
    }
    selected = {}
    for fam, members in families.items():
        sub = val_met[val_met["model"].isin(members)].sort_values("RMSE", ascending=True)
        assert not sub.empty
        selected[fam] = sub.iloc[0]["model"]

    best_single = val_met[val_met["model"].isin(ALL_MODELS)].sort_values("RMSE", ascending=True).iloc[0]["model"]
    comps = [selected["statistical"], selected["ml"], selected["deep"]]

    val_dfs = {c: pd.read_csv(val_dir / f"{c}.csv") for c in comps}
    test_dfs = {c: pd.read_csv(test_dir / f"{c}.csv") for c in comps}

    assert pd.to_datetime(val_dfs[comps[0]]["date"]).max() < pd.to_datetime(test_dfs[comps[0]]["date"]).min()

    val_actual = val_dfs[comps[0]]["actual"].values.astype(float)
    val_mean = float(np.mean(val_actual))
    val_mat_norm = np.column_stack([val_dfs[c]["prediction"].values.astype(float) / val_mean for c in comps])
    val_act_norm = val_actual / val_mean

    init_w = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    opt = minimize(
        lambda w: float(np.mean((val_act_norm - np.dot(val_mat_norm, w)) ** 2)),
        init_w,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    weights = opt.x
    if np.allclose(weights, init_w, atol=1e-6):
        nnls_w, _ = nnls(val_mat_norm, val_act_norm)
        if nnls_w.sum() > 0:
            weights = nnls_w / nnls_w.sum()
    assert not np.allclose(weights, init_w, atol=1e-6)

    test_actual = test_dfs[comps[0]]["actual"].values.astype(float)
    test_dates = test_dfs[comps[0]]["date"].values
    test_mat = np.column_stack([test_dfs[c]["prediction"].values.astype(float) for c in comps])

    hyb_preds = np.dot(test_mat, weights)
    eq_preds = np.dot(test_mat, init_w)

    hyb_m = compute_metrics(dataset, test_actual, hyb_preds)
    eq_m = compute_metrics(dataset, test_actual, eq_preds)

    t_start, t_end, n_t = str(test_dates[0]), str(test_dates[-1]), len(test_actual)
    test_met_path = ds_dir / "test_metrics.csv"
    upsert_csv_row(test_met_path, {"model": "Hybrid_validation_weighted", "test_start": t_start, "test_end": t_end, "n_test": n_t, **hyb_m})
    upsert_csv_row(test_met_path, {"model": "Hybrid_equal_weights", "test_start": t_start, "test_end": t_end, "n_test": n_t, **eq_m})

    pd.DataFrame({
        "date": test_dates,
        "actual": test_actual,
        "Hybrid_validation_weighted": hyb_preds,
        "Hybrid_equal_weights": eq_preds,
    }).to_csv(ds_dir / "hybrid_predictions.csv", index=False)

    hyb_info = {
        "selected_components": selected,
        "best_single_model_on_val": best_single,
        "validation_weighted": {"weights": dict(zip(comps, [float(w) for w in weights])), "test_metrics": hyb_m},
        "equal_weights": {"weights": dict(zip(comps, [float(w) for w in init_w])), "test_metrics": eq_m},
    }
    with open(ds_dir / "hybrid.json", "w", encoding="utf-8") as f:
        json.dump(hyb_info, f, indent=2)
    print(f"hybrid {dataset}: components={comps}, RMSE={hyb_m['RMSE']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikipedia", "education", "ecommerce", "all"], default="all")
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--stage", choices=["refine", "val", "test", "hybrid", "all"], default="all")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-gpu", action="store_true")
    args = parser.parse_args()

    if args.no_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    selected = [m.strip() for m in args.models.split(",")] if args.models else ALL_MODELS
    targets = ["wikipedia", "education", "ecommerce"] if args.dataset == "all" else [args.dataset]
    stages = ["refine", "val", "test", "hybrid"] if args.stage == "all" else [args.stage]

    for ds in targets:
        if "refine" in stages:
            run_refine_dl(ds, selected, args.data_dir, args.out_dir, args.force, args.no_gpu)
        if "val" in stages:
            run_val(ds, selected, args.data_dir, args.out_dir, args.force, args.no_gpu)
        if "test" in stages:
            run_test(ds, selected, args.data_dir, args.out_dir, args.force, args.no_gpu)
        if "hybrid" in stages:
            run_hybrid(ds, args.out_dir)


if __name__ == "__main__":
    main()
