import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def make_wikipedia_raw(data_dir, out_dir):
    df = pd.read_csv(data_dir / "train_2.csv")
    daily_totals = df.drop(columns=["Page"]).sum(axis=0, skipna=True)
    daily_totals.index = pd.to_datetime(daily_totals.index)
    daily_totals = daily_totals.sort_index()

    plt.figure(figsize=(14, 6))
    plt.plot(daily_totals.index, daily_totals.values, color="royalblue", linewidth=1.2)
    plt.title("Master Dataset: Aggregated Daily Wikipedia Traffic", fontweight="bold")
    plt.xlabel("Date")
    plt.ylabel("Total Traffic (Views)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "Figure 5.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"wikipedia Figure 5 saved (n={len(daily_totals)})")


def make_education_raw(data_dir, out_dir):
    df = pd.read_csv(data_dir / "daily-website-visitors.csv")
    df.columns = df.columns.str.strip()
    df["Page.Loads"] = df["Page.Loads"].astype(str).str.replace(",", "").astype(int)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date")

    plt.figure(figsize=(14, 6))
    plt.plot(df["Date"], df["Page.Loads"], color="blue", linewidth=1.0)
    plt.title("Website Traffic (Page Loads) over Time")
    plt.xlabel("Date")
    plt.ylabel("Page Loads (Traffic)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "Figure 7.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"education Figure 7 saved (n={len(df)})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_wikipedia_raw(data_dir, out_dir)
    make_education_raw(data_dir, out_dir)


if __name__ == "__main__":
    main()
