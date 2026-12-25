import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
})

MODEL_COLORS = {
    "ARIMA": "#1f77b4",
    "SARIMA": "#d62728",
    "HoltWinters": "#9467bd",
    "Prophet": "#2ca02c",
    "RF": "#ff7f0e",
    "XGB": "#e377c2",
    "GRU": "#17becf",
    "LSTM": "#bcbd22",
    "Hybrid": "#000000",
}

DISPLAY_NAMES = {
    "ARIMA": "ARIMA",
    "SARIMA": "SARIMA",
    "HoltWinters": "Holt-Winters",
    "Prophet": "Prophet",
    "RF": "Random Forest",
    "XGB": "XGBoost",
    "GRU": "GRU",
    "LSTM": "LSTM",
    "Hybrid": "Hybrid",
}

WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_observed_tail90(ds, data_dir):
    if ds == "wikipedia":
        df = pd.read_csv(data_dir / "train_2.csv")
        tot = df.drop(columns=["Page"]).sum(axis=0, skipna=True)
        ser = pd.Series(tot.values, index=pd.to_datetime(tot.index)).sort_index()
    elif ds == "education":
        df = pd.read_csv(data_dir / "daily-website-visitors.csv")
        df.columns = df.columns.str.strip()
        df["Page.Loads"] = df["Page.Loads"].astype(str).str.replace(",", "").astype(int)
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        ser = df.sort_values("Date").set_index("Date")["Page.Loads"]
    else:
        df = pd.read_csv(data_dir / "ga_daily.csv")
        df.columns = df.columns.str.strip()
        df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
        ser = df.sort_values("date").set_index("date")["sessions"]
    return ser.tail(90)


def make_actual_vs_pred_and_mae_heatmaps(res_dir, fig_dir):
    configs = [
        ("wikipedia", "SARIMA", "Traffic (views)"),
        ("education", "SARIMA", "Page loads"),
        ("ecommerce", "XGB", "Sessions"),
    ]
    for ds, best_test_model, ylabel in configs:
        hyb_df = pd.read_csv(res_dir / ds / "hybrid_predictions.csv")
        best_df = pd.read_csv(res_dir / ds / "test_predictions" / f"{best_test_model}.csv")
        sn_df = pd.read_csv(res_dir / ds / "test_predictions" / "SeasonalNaive.csv")

        merged = (
            hyb_df[["date", "actual", "Hybrid_validation_weighted"]]
            .merge(best_df[["date", "prediction"]].rename(columns={"prediction": best_test_model}), on="date")
            .merge(sn_df[["date", "prediction"]].rename(columns={"prediction": "SeasonalNaive"}), on="date")
        )
        merged["date_dt"] = pd.to_datetime(merged["date"])
        merged = merged.sort_values("date_dt").reset_index(drop=True)
        merged[["date", "actual", "Hybrid_validation_weighted", best_test_model, "SeasonalNaive"]].to_csv(
            fig_dir / f"actual_vs_pred_{ds}.csv", index=False
        )

        fig, ax = plt.subplots(figsize=(11, 4.6))
        ax.plot(merged["date_dt"], merged["actual"], color="black", linestyle="-", linewidth=1.6, label="Actual")
        ax.plot(merged["date_dt"], merged["Hybrid_validation_weighted"], color="black", linestyle="--", linewidth=1.5, label="Hybrid (validation weights)")
        ax.plot(merged["date_dt"], merged[best_test_model], color=MODEL_COLORS[best_test_model], linestyle="-", linewidth=1.5, label=DISPLAY_NAMES[best_test_model])
        ax.plot(merged["date_dt"], merged["SeasonalNaive"], color="#666666", linestyle=":", linewidth=1.4, label="Seasonal Naive")
        ax.set_xlabel("Date", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="best", frameon=True, fontsize=10)
        plt.tight_layout()
        plt.savefig(fig_dir / f"actual_vs_pred_{ds}.png", dpi=300, bbox_inches="tight")
        plt.close()

        merged["abs_err"] = (merged["actual"] - merged[best_test_model]).abs()
        merged["year_month"] = merged["date_dt"].dt.to_period("M").astype(str)
        merged["weekday"] = merged["date_dt"].dt.day_name()
        ym_order = sorted(merged["year_month"].unique())
        mae_mat = merged.pivot_table(index="year_month", columns="weekday", values="abs_err", aggfunc="mean").reindex(index=ym_order, columns=WEEKDAY_ORDER)
        cnt_mat = merged.pivot_table(index="year_month", columns="weekday", values="abs_err", aggfunc="count").reindex(index=ym_order, columns=WEEKDAY_ORDER).fillna(0).astype(int)
        mae_mat.to_csv(fig_dir / f"mae_heatmap_{ds}.csv")
        cnt_mat.to_csv(fig_dir / f"mae_heatmap_{ds}_counts.csv")

        plt.figure(figsize=(10.2, max(4.2, 0.55 * len(ym_order) + 1.5)))
        sns.heatmap(mae_mat, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5, cbar_kws={"label": "Mean absolute error"})
        plt.xlabel("Day of week", fontsize=10)
        plt.ylabel("Month", fontsize=10)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(fig_dir / f"mae_heatmap_{ds}.png", dpi=300, bbox_inches="tight")
        plt.close()


def make_multistep_ratio(res_dir, fig_dir):
    panels = [
        ("wikipedia", "(a) Wikipedia, 19 origins", "multistep_summary.csv"),
        ("education", "(b) Educational, 58 origins", "multistep_summary.csv"),
        ("ecommerce", "(c) E-Commerce, 50 origins", "multistep_summary_excl_M3.csv"),
    ]
    plot_models = ["HoltWinters", "SARIMA", "XGB", "Hybrid", "GRU", "LSTM"]
    csv_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)
    handles, labels = [], []

    for idx, (ds, panel_lbl, fname) in enumerate(panels):
        ax = axes[idx]
        df = pd.read_csv(res_dir / ds / "multistep" / fname)
        sn = df[df["model"] == "SeasonalNaive"].set_index("horizon")["RMSE"].to_dict()
        for m in plot_models:
            sub = df[df["model"] == m].sort_values("horizon").copy()
            sub["ratio"] = sub.apply(lambda r: r["RMSE"] / sn[r["horizon"]], axis=1)
            lw = 2.2 if m == "Hybrid" else 1.5
            line, = ax.plot(sub["horizon"], sub["ratio"], label=DISPLAY_NAMES[m], color=MODEL_COLORS[m], linewidth=lw)
            if idx == 0:
                handles.append(line)
                labels.append(DISPLAY_NAMES[m])
            for _, r in sub.iterrows():
                csv_rows.append({"dataset": ds, "model": DISPLAY_NAMES[m], "horizon": int(r["horizon"]), "ratio_to_SeasonalNaive": float(r["ratio"])})
        ref_line = ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.3, label="Seasonal Naive")
        if idx == 0:
            handles.append(ref_line)
            labels.append("Seasonal Naive")
        ax.set_xlabel("Forecast horizon (days)", fontsize=10)
        if idx == 0:
            ax.set_ylabel("RMSE ratio to Seasonal Naive", fontsize=10)
        ax.text(0.5, -0.22, panel_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=True, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(fig_dir / "multistep_ratio.png", dpi=300, bbox_inches="tight")
    plt.close()
    pd.DataFrame(csv_rows).to_csv(fig_dir / "multistep_ratio.csv", index=False)


def make_projection_30d(data_dir, res_dir, fig_dir):
    panels = [
        ("wikipedia", "(a) Wikipedia", "HoltWinters"),
        ("education", "(b) Educational", "LSTM"),
        ("ecommerce", "(c) E-Commerce", "XGB"),
    ]
    models_8 = ["ARIMA", "SARIMA", "HoltWinters", "Prophet", "RF", "XGB", "GRU", "LSTM"]
    csv_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    handles, labels = [], []

    for idx, (ds, panel_lbl, val_selected) in enumerate(panels):
        ax = axes[idx]
        obs = load_observed_tail90(ds, data_dir)
        proj = pd.read_csv(res_dir / ds / "project" / "projection_30d.csv")
        p_dates = pd.to_datetime(proj["date"])
        band_min = proj[models_8].min(axis=1).values
        band_max = proj[models_8].max(axis=1).values
        l_obs, = ax.plot(obs.index, obs.values, color="black", linewidth=1.6, label="Observed (90d)")
        l_hyb, = ax.plot(p_dates, proj["Hybrid"].values, color=MODEL_COLORS["Hybrid"], linewidth=2.4, label="Hybrid")
        l_vs, = ax.plot(p_dates, proj[val_selected].values, color=MODEL_COLORS[val_selected], linewidth=1.8, linestyle="-.", label=f"Validation-selected ({DISPLAY_NAMES[val_selected]})")
        l_band = ax.fill_between(p_dates, band_min, band_max, color="steelblue", alpha=0.2, label="8-model min-max band")
        ax.axvline(obs.index.max(), color="gray", linestyle="--", linewidth=1.2)
        ax.text(0.03, 0.94, "Illustrative, not part of the evaluation", transform=ax.transAxes, ha="left", va="top", fontsize=10, style="italic", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.8, edgecolor="none"))
        if idx == 0:
            handles = [l_obs, l_hyb, l_vs, l_band]
            labels = ["Observed (90d)", "Hybrid", "Validation-selected single", "8-model min-max band"]
        ax.set_xlabel("Date", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Traffic", fontsize=10)
        ax.tick_params(axis="x", rotation=25)
        ax.text(0.5, -0.26, panel_lbl, transform=ax.transAxes, ha="center", va="top", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.4)
        for i_d, d_str in enumerate(proj["date"]):
            csv_rows.append({
                "dataset": ds,
                "date": d_str,
                "Hybrid": float(proj["Hybrid"].iloc[i_d]),
                "validation_selected_model": DISPLAY_NAMES[val_selected],
                "validation_selected_pred": float(proj[val_selected].iloc[i_d]),
                "band_min_8models": float(band_min[i_d]),
                "band_max_8models": float(band_max[i_d]),
            })

    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, -0.06))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(fig_dir / "projection_30d.png", dpi=300, bbox_inches="tight")
    plt.close()
    pd.DataFrame(csv_rows).to_csv(fig_dir / "projection_30d.csv", index=False)


def make_mape_heatmap(res_dir, fig_dir):
    models_8 = ["ARIMA", "SARIMA", "HoltWinters", "Prophet", "RF", "XGB", "GRU", "LSTM"]
    ds_list = [("wikipedia", "Wikipedia"), ("education", "Educational"), ("ecommerce", "E-Commerce")]
    mat = {}
    for ds, lbl in ds_list:
        tm = pd.read_csv(res_dir / ds / "test_metrics.csv")
        tm = tm[~tm["model"].str.contains("_seed")].set_index("model")
        mat[lbl] = [float(tm.loc[m, "MAPE"]) for m in models_8]
    df_hm = pd.DataFrame(mat, index=[DISPLAY_NAMES[m] for m in models_8])
    df_hm.to_csv(fig_dir / "mape_heatmap.csv")

    plt.figure(figsize=(8.2, 5.2))
    sns.heatmap(df_hm, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.6, cbar_kws={"label": "MAPE (%)"})
    plt.xlabel("Traffic Domains", fontsize=10)
    plt.ylabel("Prediction Models", fontsize=10)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(fig_dir / "mape_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    res_dir = Path(args.out_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_actual_vs_pred_and_mae_heatmaps(res_dir, fig_dir)
    make_multistep_ratio(res_dir, fig_dir)
    make_projection_30d(data_dir, res_dir, fig_dir)
    make_mape_heatmap(res_dir, fig_dir)
    print(f"Section 7 figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
