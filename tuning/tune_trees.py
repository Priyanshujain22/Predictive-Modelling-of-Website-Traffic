import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.core import load_dataset


COARSE_TREE_SPACES = {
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
}

REFINED_TREE_SPACES = {
    "RF": {
        "n_estimators": [300, 500, 800],
        "max_depth": [10, 20, 30, None],
        "min_samples_leaf": [1, 2, 4],
        "min_samples_split": [2, 5, 10],
        "max_features": [0.33, 0.5, 1.0],
    },
    "XGB": {
        "n_estimators": [300, 500, 800],
        "learning_rate": [0.01, 0.02, 0.03],
        "max_depth": [2, 3, 4],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "tree_method": ["exact"],
    },
}


def run_cv_search(model_name, grid, X_fit, y_fit):
    t0 = time.perf_counter()
    tscv = TimeSeriesSplit(n_splits=3)
    mape_scorer = make_scorer(lambda y_t, y_p: np.mean(np.abs((y_t - y_p) / y_t)) * 100.0, greater_is_better=False)
    scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "mape": mape_scorer, "r2": "r2"}
    est = RandomForestRegressor(random_state=42, n_jobs=-1) if model_name == "RF" else XGBRegressor(random_state=42, n_jobs=-1, tree_method="exact")
    gs = GridSearchCV(est, param_grid=grid, cv=tscv, scoring=scoring, refit="rmse", n_jobs=-1, verbose=0)
    gs.fit(X_fit, y_fit)
    elapsed = time.perf_counter() - t0
    cv = gs.cv_results_
    rows = []
    for i, p in enumerate(cv["params"]):
        rows.append({
            "config": json.dumps(p),
            "RMSE": float(-cv["mean_test_rmse"][i]),
            "MAE": float(-cv["mean_test_mae"][i]),
            "MAPE": float(-cv["mean_test_mape"][i]),
            "R2": float(cv["mean_test_r2"][i]),
            "seconds": float(cv["mean_fit_time"][i] * 3.0),
            "status": "ok",
        })
    df = pd.DataFrame(rows)
    return df, gs.best_params_, float(-gs.best_score_), elapsed


def tune_trees_dataset(dataset, data_dir, out_dir, force):
    _, train_series, test_series, X_train, y_train, _, _ = load_dataset(dataset, data_dir)
    fit_len = int(len(train_series) * 0.80)
    val_start = train_series.iloc[fit_len:].index.min()
    X_fit = X_train.loc[X_train.index < val_start]
    y_fit = y_train.loc[y_train.index < val_start]
    assert X_fit.index.max() < val_start and val_start < test_series.index.min()

    tune_dir = Path(out_dir) / dataset / "tuning"
    tune_dir.mkdir(parents=True, exist_ok=True)
    final_path = tune_dir / "best_settings_final.json"
    final_best = json.loads(final_path.read_text(encoding="utf-8")) if final_path.exists() else {}

    for model_name in ["RF", "XGB"]:
        c_csv = tune_dir / f"{model_name}_search.csv"
        r_csv = tune_dir / f"{model_name}_search_refined.csv"
        if c_csv.exists() and not force:
            df_c = pd.read_csv(c_csv)
            ok_c = df_c[df_c["status"] == "ok"].sort_values("RMSE", ascending=True)
            c_cfg, c_rmse = json.loads(ok_c.iloc[0]["config"]), float(ok_c.iloc[0]["RMSE"])
        else:
            df_c, c_cfg, c_rmse, c_sec = run_cv_search(model_name, COARSE_TREE_SPACES[model_name], X_fit, y_fit)
            df_c.to_csv(c_csv, index=False)
            print(f"tree coarse {dataset}/{model_name}: RMSE={c_rmse:.4f}, time={c_sec:.1f}s")

        if r_csv.exists() and not force:
            df_r = pd.read_csv(r_csv)
            ok_r = df_r[df_r["status"] == "ok"].sort_values("RMSE", ascending=True)
            r_cfg, r_rmse = json.loads(ok_r.iloc[0]["config"]), float(ok_r.iloc[0]["RMSE"])
        else:
            df_r, r_cfg, r_rmse, r_sec = run_cv_search(model_name, REFINED_TREE_SPACES[model_name], X_fit, y_fit)
            df_r.to_csv(r_csv, index=False)
            print(f"tree refined {dataset}/{model_name}: RMSE={r_rmse:.4f}, time={r_sec:.1f}s")

        if r_rmse < c_rmse:
            win_stage, win_cfg, win_rmse = "refined", r_cfg, r_rmse
        else:
            win_stage, win_cfg, win_rmse = "coarse", c_cfg, c_rmse

        final_best[model_name] = {
            "winning_stage": win_stage,
            "best_config": win_cfg,
            "best_val_RMSE": win_rmse,
            "coarse_best_val_RMSE": c_rmse,
            "refined_best_val_RMSE": r_rmse,
        }
        print(f"tree selected {dataset}/{model_name}: {win_stage} (RMSE={win_rmse:.4f})")

    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(final_best, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikipedia", "education", "ecommerce", "all"], default="all")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    targets = ["wikipedia", "education", "ecommerce"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        tune_trees_dataset(ds, args.data_dir, args.out_dir, args.force)


if __name__ == "__main__":
    main()
