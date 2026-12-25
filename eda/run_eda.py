import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")


def save_fig(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def stationarity_stats(series):
    adf_res = adfuller(series.dropna(), autolag="AIC")
    kpss_res = kpss(series.dropna(), regression="c", nlags="auto")
    return {
        "ADF": {
            "statistic": float(adf_res[0]),
            "p_value": float(adf_res[1]),
            "critical_values": {k: float(v) for k, v in adf_res[4].items()},
        },
        "KPSS": {
            "statistic": float(kpss_res[0]),
            "p_value": float(kpss_res[1]),
            "critical_values": {k: float(v) for k, v in kpss_res[3].items()},
        },
    }


def run_wikipedia_eda(data_dir, out_dir):
    eda_dir = out_dir / "wikipedia" / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_dir / "train_2.csv")
    date_cols = [c for c in df.columns if c != "Page"]
    tot = df[date_cols].sum(axis=0, skipna=True)
    ser = pd.Series(tot.values, index=pd.to_datetime(tot.index)).sort_index()

    missing_per_page = df[date_cols].isna().sum(axis=1)
    n_missing_pages = int((missing_per_page > 0).sum())
    page_means = df[date_cols].mean(axis=1, skipna=True)
    page_sums = df[date_cols].sum(axis=1, skipna=True)
    missing_summary = {
        "n_pages": int(len(df)),
        "n_days": int(len(date_cols)),
        "n_pages_with_missing": n_missing_pages,
        "pct_pages_with_missing": float(n_missing_pages / len(df) * 100.0),
        "pct_missing_cells": float(df[date_cols].isna().sum().sum() / (len(df) * len(date_cols)) * 100.0),
        "pct_views_from_incomplete_pages": float(page_sums[missing_per_page > 0].sum() / page_sums.sum() * 100.0),
        "mean_views_complete_pages": float(page_means[missing_per_page == 0].mean()),
        "mean_views_incomplete_pages": float(page_means[missing_per_page > 0].mean()),
    }
    with open(eda_dir / "missingness_summary.json", "w", encoding="utf-8") as f:
        json.dump(missing_summary, f, indent=2)

    pd.DataFrame({
        "date": ser.index.strftime("%Y-%m-%d"),
        "pages_available": df[date_cols].notna().sum(axis=0).values,
        "total_views": ser.values,
    }).to_csv(eda_dir / "missing_per_date.csv", index=False)

    stats = stationarity_stats(ser)
    with open(eda_dir / "stationarity.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    rm7 = ser.rolling(7).mean()
    rm30 = ser.rolling(30).mean()
    plt.figure(figsize=(14, 6))
    plt.plot(ser.index, ser.values, label="Actual Traffic", color="lightgray", alpha=0.7)
    plt.plot(rm7.index, rm7.values, label="7-Day Rolling Mean", color="blue", linewidth=1.5)
    plt.plot(rm30.index, rm30.values, label="30-Day Rolling Mean", color="red", linewidth=2.0)
    plt.title("D1-D3: Daily Traffic Timeline with Rolling Averages")
    plt.xlabel("Date")
    plt.ylabel("Total Views")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "d1_d3_timeline_rolling_means.png")

    dow = ser.groupby(ser.index.day_name()).mean().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    dow.to_csv(eda_dir / "day_of_week_summary.csv", header=["mean_views"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf(ser.dropna(), lags=35, ax=axes[0])
    plot_pacf(ser.dropna(), lags=35, ax=axes[1])
    plt.tight_layout()
    save_fig(eda_dir / "d9_d10_acf_pacf.png")
    print(f"wikipedia EDA done: n={len(ser)}, mean={ser.mean():.2f}, ADF_p={stats['ADF']['p_value']:.4f}")


def run_education_eda(data_dir, out_dir):
    eda_dir = out_dir / "education" / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_dir / "daily-website-visitors.csv")
    df.columns = df.columns.str.strip()
    for col in ["Page.Loads", "Unique.Visits", "First.Time.Visits", "Returning.Visits"]:
        df[col] = df[col].astype(str).str.replace(",", "").astype(int)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date").reset_index(drop=True)
    ser = df.set_index("Date")["Page.Loads"]

    stats = stationarity_stats(ser)
    with open(eda_dir / "stationarity.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = ser.groupby(ser.index.day_name()).mean().reindex(dow_order)
    plt.figure(figsize=(10, 5))
    bars = plt.bar(dow.index, dow.values, color="mediumseagreen", edgecolor="black")
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2.0, h + 40, f"{h:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.title("Block 4: Average Page Loads by Day of the Week")
    plt.xlabel("Day of Week")
    plt.ylabel("Average Page Loads")
    plt.xticks(rotation=15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "block4_day_of_week_bar.png")

    yearly = ser.groupby(ser.index.year).mean()
    plt.figure(figsize=(10, 5))
    bars = plt.bar(yearly.index.astype(str), yearly.values, color="steelblue", edgecolor="black")
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2.0, h + 40, f"{h:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.title("Block 4: Long-Term Growth (Average Page Loads per Year)")
    plt.xlabel("Year")
    plt.ylabel("Average Page Loads")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "block4_yearly_bar.png")

    corr = df[["Page.Loads", "Unique.Visits", "First.Time.Visits", "Returning.Visits"]].corr()
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.tight_layout()
    save_fig(eda_dir / "block5_correlation_heatmap.png")
    print(f"education EDA done: n={len(ser)}, mean={ser.mean():.2f}, ADF_p={stats['ADF']['p_value']:.4f}")


def run_ecommerce_eda(data_dir, out_dir):
    eda_dir = out_dir / "ecommerce" / "eda"
    eda_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_dir / "ga_daily.csv")
    df.columns = df.columns.str.strip()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
    df = df.sort_values("date").reset_index(drop=True)
    ser = df.set_index("date")["sessions"]

    stats = stationarity_stats(ser)
    with open(eda_dir / "stationarity.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    plt.figure(figsize=(14, 5))
    plt.plot(ser.index, ser.values, color="tab:blue", linewidth=1.0, label="Daily Traffic")
    plt.title("E-commerce Daily Traffic (Sessions Timeline)", fontweight="bold")
    plt.xlabel("Timeline (Date)")
    plt.ylabel("Traffic (Sessions)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "section_d1_sessions.png")

    rm7 = ser.rolling(7).mean()
    rm30 = ser.rolling(30).mean()
    plt.figure(figsize=(14, 6))
    plt.plot(ser.index, ser.values, color="lightgray", alpha=0.7, label="Actual Sessions")
    plt.plot(rm7.index, rm7.values, color="blue", linewidth=1.5, label="7-Day Rolling Mean")
    plt.plot(rm30.index, rm30.values, color="red", linewidth=2.0, label="30-Day Rolling Mean")
    plt.title("Section E: Trend Analysis of Sessions", fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Sessions")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "section_e_rolling_means.png")

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = ser.groupby(ser.index.day_name()).mean().reindex(dow_order)
    plt.figure(figsize=(10, 5))
    bars = plt.bar(dow.index, dow.values, color="teal", edgecolor="black")
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2.0, h + 15, f"{h:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.title("F1: Average Sessions by Weekday", fontweight="bold")
    plt.xlabel("Day of the Week")
    plt.ylabel("Average Sessions")
    plt.xticks(rotation=15)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "section_f1_weekday_bar.png")

    yearly = ser.groupby(ser.index.year).mean()
    plt.figure(figsize=(10, 5))
    bars = plt.bar(yearly.index.astype(str), yearly.values, color="darkkhaki", edgecolor="black")
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2.0, h + 20, f"{h:,.0f}", ha="center", va="bottom", fontsize=9)
    plt.title("F4: Average Sessions by Year", fontweight="bold")
    plt.xlabel("Year")
    plt.ylabel("Average Sessions")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    save_fig(eda_dir / "section_f4_year_bar.png")
    print(f"ecommerce EDA done: n={len(ser)}, mean={ser.mean():.2f}, ADF_p={stats['ADF']['p_value']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["wikipedia", "education", "ecommerce", "all"], default="all")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    targets = ["wikipedia", "education", "ecommerce"] if args.dataset == "all" else [args.dataset]
    for ds in targets:
        if ds == "wikipedia":
            run_wikipedia_eda(data_dir, out_dir)
        elif ds == "education":
            run_education_eda(data_dir, out_dir)
        elif ds == "ecommerce":
            run_ecommerce_eda(data_dir, out_dir)


if __name__ == "__main__":
    main()
