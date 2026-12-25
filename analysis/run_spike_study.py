import argparse
import json
import os
import socket
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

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

SPIKE_DATE = pd.Timestamp("2021-01-31")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.no_gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    out_root = Path(args.out_dir)
    sp_dir = out_root / "ecommerce" / "spike_study"
    pred_dir = sp_dir / "spike_test_predictions"
    if (sp_dir / "spike_comparison.csv").exists() and not args.force:
        return
    pred_dir.mkdir(parents=True, exist_ok=True)

    raw_series, train_raw, test_raw, _, _, _, _ = load_dataset("ecommerce", args.data_dir)
    raw_vals = raw_series.values.astype(float)
    n_tr = len(train_raw)
    train_val_max = float(train_raw.values.max())

    clean_vals = np.copy(raw_vals)
    changed_rows = []
    for t in range(n_tr, len(raw_vals)):
        hist_win = raw_vals[max(0, t - 28) : t]
        cap = 3.0 * float(np.median(hist_win))
        if raw_vals[t] > cap and raw_vals[t] > train_val_max:
            clean_vals[t] = cap
            changed_rows.append({
                "date": raw_series.index[t].strftime("%Y-%m-%d"),
                "raw": raw_vals[t],
                "cleaned": cap,
                "train_val_max": train_val_max,
            })

    assert len(changed_rows) == 1
    pd.DataFrame(changed_rows).to_csv(sp_dir / "changed_dates.csv", index=False)

    clean_series = pd.Series(clean_vals, index=raw_series.index)
    train_clean = clean_series.loc[train_raw.index]
    test_clean = clean_series.loc[test_raw.index]
    assert np.array_equal(train_clean.values, train_raw.values)

    ml_c = build_ml_features(clean_series, include_weekend=True)
    X_tr_c = ml_c.loc[ml_c.index < test_raw.index.min()].drop(columns=["y"])
    y_tr_c = ml_c.loc[ml_c.index < test_raw.index.min(), "y"]
    X_te_c = ml_c.loc[ml_c.index >= test_raw.index.min()].drop(columns=["y"])

    hyb_main = json.loads((out_root / "ecommerce" / "hybrid.json").read_text(encoding="utf-8"))
    comps = list(hyb_main["validation_weighted"]["weights"].keys())
    weights = np.array([hyb_main["validation_weighted"]["weights"][c] for c in comps], dtype=float)
    with open(sp_dir / "spike_hybrid.json", "w", encoding="utf-8") as f:
        json.dump({
            "reran_validation": False,
            "selected_components": hyb_main["selected_components"],
            "weights": hyb_main["validation_weighted"]["weights"],
        }, f, indent=2)

    bf = json.loads((out_root / "ecommerce" / "tuning" / "best_settings_final.json").read_text(encoding="utf-8"))
    test_preds_c, met_rows, tim_rows = {}, [], []
    hostname = socket.gethostname()
    test_dates_str = [d.strftime("%Y-%m-%d") for d in test_raw.index]

    def save_pred(name, arr):
        pd.DataFrame({"date": test_dates_str, "actual": test_raw.values, "prediction": arr}).to_csv(
            pred_dir / f"{name}.csv", index=False
        )

    for label, src in [("Naive_raw_hist", raw_series), ("Naive_clean_hist", clean_series)]:
        p = np.array([src.iloc[n_tr + i - 1] for i in range(len(test_raw))], dtype=float)
        test_preds_c[label] = p
        save_pred(label, p)
        met_rows.append({"model": label, **compute_metrics("ecommerce", test_raw.values, p)})

    for label, src in [("SeasonalNaive_raw_hist", raw_series), ("SeasonalNaive_clean_hist", clean_series)]:
        p = np.array([src.iloc[n_tr + i - 7] for i in range(len(test_raw))], dtype=float)
        test_preds_c[label] = p
        save_pred(label, p)
        met_rows.append({"model": label, **compute_metrics("ecommerce", test_raw.values, p)})

    scaler_logs = []
    for t in range(0, len(test_raw), 30):
        scaler_logs.append({
            "refit_step": t,
            "refit_date": test_raw.index[t].strftime("%Y-%m-%d"),
            "raw_scaler_max": float(np.concatenate([train_raw.values, test_raw.values[:t]]).max()),
            "clean_scaler_max": float(np.concatenate([train_clean.values, test_clean.values[:t]]).max()),
        })
    pd.DataFrame(scaler_logs).to_csv(sp_dir / "scaler_max_comparison.csv", index=False)

    for m_name in ALL_MODELS:
        cfg = bf[m_name]["best_config"]
        if m_name in ("GRU", "LSTM"):
            t0 = time.perf_counter()
            tp_arr, tr_s, pr_s, n_ref, dev = walk_forward_dl("ecommerce", m_name, cfg, train_clean, test_clean, seed=42, no_gpu=args.no_gpu)
            tot_s = time.perf_counter() - t0
            test_preds_c[m_name] = tp_arr
            save_pred(m_name, tp_arr)
            m = compute_metrics("ecommerce", test_raw.values, tp_arr)
            met_rows.append({"model": m_name, **m})
            tim_rows.append({"model": m_name, "train_time_s": tr_s, "predict_time_s": pr_s, "total_time_s": tot_s, "n_refits": n_ref, "device": dev, "hostname": hostname})
        else:
            t0 = time.perf_counter()
            tp_arr, tr_s, pr_s, n_ref = walk_forward_stat_or_tree(m_name, cfg, train_clean, test_clean, X_tr_c, y_tr_c, X_te_c)
            tot_s = time.perf_counter() - t0
            test_preds_c[m_name] = tp_arr
            save_pred(m_name, tp_arr)
            m = compute_metrics("ecommerce", test_raw.values, tp_arr)
            met_rows.append({"model": m_name, **m})
            tim_rows.append({"model": m_name, "train_time_s": tr_s, "predict_time_s": pr_s, "total_time_s": tot_s, "n_refits": n_ref, "device": "CPU", "hostname": hostname})
        print(f"spike_study {m_name}: RMSE={m['RMSE']:.4f}")

    t_mat = np.column_stack([test_preds_c[c] for c in comps])
    test_preds_c["Hybrid_validation_weighted"] = np.dot(t_mat, weights)
    test_preds_c["Hybrid_equal_weights"] = np.dot(t_mat, np.array([1.0 / 3, 1.0 / 3, 1.0 / 3]))
    for hk in ["Hybrid_validation_weighted", "Hybrid_equal_weights"]:
        save_pred(hk, test_preds_c[hk])
        met_rows.append({"model": hk, **compute_metrics("ecommerce", test_raw.values, test_preds_c[hk])})

    met_df = pd.DataFrame(met_rows)
    met_df.to_csv(sp_dir / "spike_metrics.csv", index=False)
    pd.DataFrame(tim_rows).to_csv(sp_dir / "spike_timings.csv", index=False)

    m1_set = {SPIKE_DATE}
    m2_set = {SPIKE_DATE, SPIKE_DATE + pd.Timedelta(days=1), SPIKE_DATE + pd.Timedelta(days=7)}
    m3_set = {SPIKE_DATE + pd.Timedelta(days=d) for d in range(29)}
    mask_rows = []
    for m_name, prd in test_preds_c.items():
        for mk, mset in [("all", set()), ("excl_M1", m1_set), ("excl_M2", m2_set), ("excl_M3", m3_set)]:
            keep = ~test_raw.index.isin(mset)
            mask_rows.append({"model": m_name, "mask": mk, **base_metrics(test_raw.values[keep], prd[keep])})
        for mk, sm in [("pre_spike", test_raw.index < SPIKE_DATE), ("post_spike", test_raw.index > SPIKE_DATE)]:
            mask_rows.append({"model": m_name, "mask": mk, **base_metrics(test_raw.values[sm], prd[sm])})
    pd.DataFrame(mask_rows).to_csv(sp_dir / "spike_masks.csv", index=False)

    main_m = pd.read_csv(out_root / "ecommerce" / "test_metrics.csv")
    main_sub = main_m[~main_m["model"].str.contains("_seed")][["model", "RMSE", "R2", "robust_RMSE"]].rename(
        columns={"RMSE": "RMSE_main", "R2": "R2_main", "robust_RMSE": "robust_RMSE_main"}
    )
    clean_map = met_df.copy()
    clean_map["model"] = clean_map["model"].replace({"Naive_clean_hist": "Naive", "SeasonalNaive_clean_hist": "SeasonalNaive"})
    clean_map = clean_map[~clean_map["model"].isin(["Naive_raw_hist", "SeasonalNaive_raw_hist"])][
        ["model", "RMSE", "R2", "robust_RMSE", "MAE", "MAPE"]
    ].rename(columns={
        "RMSE": "RMSE_clean",
        "R2": "R2_clean",
        "robust_RMSE": "robust_RMSE_clean",
        "MAE": "MAE_clean",
        "MAPE": "MAPE_clean",
    })
    comp = main_sub.merge(clean_map, on="model", how="inner")
    comp.to_csv(sp_dir / "spike_comparison.csv", index=False)


if __name__ == "__main__":
    main()
