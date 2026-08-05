import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss
import warnings
warnings.filterwarnings("ignore")

# Load the dataset
print("Loading dataset...")
df = pd.read_csv("train_2.csv")
print("Dataset loaded successfully.\n")

# 1. Dataset Overview
print("--- Dataset Overview ---")
print(f"Total Rows: {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")

page_dtype = df["Page"].dtype
print(f"Data type of 'Page' identifier: {page_dtype}")

date_columns = df.columns[1:]
parsed_dates = pd.to_datetime(date_columns)

print(f"Date range: {parsed_dates.min().strftime('%Y-%m-%d')} to {parsed_dates.max().strftime('%Y-%m-%d')}")
print(f"Total Days recorded: {len(parsed_dates)}\n")

# Verify data continuity
has_duplicates = len(date_columns) != len(set(date_columns))
ideal_range = pd.date_range(start=parsed_dates.min(), end=parsed_dates.max())

if len(ideal_range) == len(parsed_dates) and not has_duplicates:
    print("Data continuity verified: Dates are perfectly continuous with no gaps or duplicates.\n")
else:
    print("Data continuity warning: Gaps or duplicates found in the date columns.\n")

# 2. Page-Level Missing Value Analysis
# Validates the choice of aggregation by analyzing missing values across pages.
print("--- Missing Values Analysis ---")
missing_per_page = df.iloc[:, 1:].isnull().sum(axis=1)

print(f"Average missing days per page: {missing_per_page.mean():.2f}")
print(f"Median missing days per page: {missing_per_page.median():.2f}")
print(f"Maximum missing days on a single page: {missing_per_page.max()}\n")

plt.figure(figsize=(7, 4))
plt.hist(missing_per_page, bins=30, color="lightcoral", edgecolor="black")
plt.title("Distribution of Missing Values Per Page")
plt.xlabel("Number of Missing Days")
plt.ylabel("Number of Pages")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.show()

# 3. Missing Values Trend Over Time
missing_per_date = df.iloc[:, 1:].isnull().sum(axis=0)

plt.figure(figsize=(12, 4))
plt.plot(pd.to_datetime(missing_per_date.index), missing_per_date.values, color="darkorange")
plt.title("Missing Values Over Time")
plt.xlabel("Date")
plt.ylabel("Missing Values Count")
plt.grid(True, linestyle="--", alpha=0.5)
plt.show()

# 4. Traffic Distribution
# Calculates average traffic per page (ignoring missing values)
mean_traffic_per_page = df.iloc[:, 1:].mean(axis=1)

plt.figure(figsize=(7, 4))
plt.hist(mean_traffic_per_page + 1, bins=np.logspace(0, 6, 50), color="mediumpurple", edgecolor="black")
plt.gca().set_xscale("log")
plt.title("Traffic Distribution Across Pages (Log Scale)")
plt.xlabel("Average Daily Views (Log Scale, +1 offset)")
plt.ylabel("Number of Pages")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.show()

# 5. Traffic Tier Analysis
print("--- Traffic Tier Breakdown ---")
def assign_tier(views):
    if views < 10:
        return "Tiny (<10 views)"
    elif views < 100:
        return "Small (10-99 views)"
    elif views < 1000:
        return "Medium (100-999 views)"
    else:
        return "Large (>=1000 views)"

page_tiers = mean_traffic_per_page.apply(assign_tier)
tier_counts = page_tiers.value_counts().reindex([
    "Tiny (<10 views)",
    "Small (10-99 views)",
    "Medium (100-999 views)",
    "Large (>=1000 views)",
])
tier_percentages = (tier_counts / len(df)) * 100

print(tier_percentages.round(2).to_string())
print()

plt.figure(figsize=(8, 5))
ax9 = tier_counts.plot(kind="bar", color="seagreen", edgecolor="black")
plt.title("Pages Grouped by Traffic Tiers")
plt.xlabel("Traffic Tier")
plt.ylabel("Number of Pages")
plt.xticks(rotation=15)

for p in ax9.patches:
    ax9.annotate(f"{int(p.get_height())} ({p.get_height()/len(df)*100:.1f}%)",
                 (p.get_x() + p.get_width() / 2.0, p.get_height()), ha="center", va="bottom")

plt.tight_layout()
plt.show()

# 6. Missingness vs. Traffic
# Compares traffic volume between pages with complete records and pages with missing values
has_missing = missing_per_page > 0
traffic_with_missing = mean_traffic_per_page[has_missing]
traffic_without_missing = mean_traffic_per_page[~has_missing]

print("--- Impact of Missing Data on Traffic ---")
print(f"Mean traffic for pages with missing values: {traffic_with_missing.mean():.2f}")
print(f"Mean traffic for pages without missing values: {traffic_without_missing.mean():.2f}\n")

plt.figure(figsize=(6, 5))
plt.boxplot([traffic_with_missing + 1, traffic_without_missing + 1],
            tick_labels=["With Missing Values", "Complete Data"],
            patch_artist=True, boxprops=dict(facecolor="lightblue"))
plt.yscale("log")
plt.title("Traffic Distribution: Missing vs Complete Pages")
plt.ylabel("Average Daily Views (Log Scale)")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.show()

# 7. Aggregated Daily Traffic Construction
# Sums traffic across all pages to create the primary time series for modeling.
print("--- Aggregated Daily Traffic (Target Series) ---")
total_daily_traffic = df.iloc[:, 1:].sum(axis=0, min_count=1)
total_daily_traffic.index = pd.to_datetime(total_daily_traffic.index)

stats_summary = total_daily_traffic.describe()
print(f"Mean daily traffic: {stats_summary['mean']:.2f}")
print(f"Median daily traffic: {stats_summary['50%']:.2f}")
print(f"Max daily traffic: {stats_summary['max']:.2f}\n")

plt.figure(figsize=(8, 5))
plt.hist(total_daily_traffic, bins=30, color="dodgerblue", edgecolor="black")
plt.title("Distribution of Aggregated Daily Wikipedia Traffic")
plt.xlabel("Total Daily Views")
plt.ylabel("Frequency")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show()

# Identify potential upper outliers based on the distribution
plt.figure(figsize=(6, 5))
plt.boxplot(total_daily_traffic, tick_labels=["Total Daily Traffic"],
            patch_artist=True, boxprops=dict(facecolor="lightgreen"))
plt.title("Outlier Investigation for Daily Traffic")
plt.ylabel("Total Daily Views")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# 8. Time Series & Trend Analysis
print("--- Time Series Trends & Autocorrelation ---")
rolling_mean_7 = total_daily_traffic.rolling(window=7).mean()
rolling_mean_30 = total_daily_traffic.rolling(window=30).mean()

plt.figure(figsize=(14, 6))
plt.plot(total_daily_traffic.index, total_daily_traffic.values, label="Actual Traffic", color="lightgray", alpha=0.7)
plt.plot(rolling_mean_7.index, rolling_mean_7.values, label="7-Day Rolling Mean", color="blue", linewidth=1.5)
plt.plot(rolling_mean_30.index, rolling_mean_30.values, label="30-Day Rolling Mean", color="red", linewidth=2.0)
plt.title("Daily Traffic Timeline with Rolling Averages")
plt.xlabel("Date")
plt.ylabel("Total Views")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# Day of week seasonality
day_of_week_traffic = total_daily_traffic.groupby(total_daily_traffic.index.day_name()).mean()
days_ordered = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
day_of_week_traffic = day_of_week_traffic.reindex(days_ordered)

plt.figure(figsize=(8, 4))
ax_days = day_of_week_traffic.plot(kind="bar", color="teal", edgecolor="black")
plt.title("Average Weekly Traffic Distribution by Day")
plt.xlabel("Day of Week")
plt.ylabel("Average Total Views")
plt.xticks(rotation=15)
for p in ax_days.patches:
    ax_days.annotate(f"{p.get_height():,.0f}", (p.get_x() + p.get_width() / 2.0, p.get_height()), ha="center", va="bottom")
plt.tight_layout()
plt.show()

# Monthly and Yearly Trends
monthly_traffic = total_daily_traffic.groupby(total_daily_traffic.index.to_period("M")).mean()
yearly_traffic = total_daily_traffic.groupby(total_daily_traffic.index.to_period("Y")).mean()

plt.figure(figsize=(10, 4))
monthly_traffic.plot(kind="line", marker="o", color="darkred", linewidth=2)
plt.title("Long-term Monthly Aggregated Trends")
plt.xlabel("Month")
plt.ylabel("Average Daily Views")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# ACF and PACF Plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
plot_acf(total_daily_traffic, lags=35, ax=ax1, title="Autocorrelation Function (ACF)")
plot_pacf(total_daily_traffic, lags=35, ax=ax2, title="Partial Autocorrelation (PACF)")
plt.tight_layout()
plt.show()

# Stationarity Tests
print("\n[Running Stationarity Tests]")
adf_result = adfuller(total_daily_traffic)
print(f"ADF Statistic: {adf_result[0]:.4f}, p-value: {adf_result[1]:.4f}")

kpss_result = kpss(total_daily_traffic, regression="c", nlags="auto")
print(f"KPSS Statistic: {kpss_result[0]:.4f}, p-value: {kpss_result[1]:.4f}")
print("\n--- EDA Complete ---")