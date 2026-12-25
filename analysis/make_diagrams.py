import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

DARK = "#1B365D"
MID = "#4A6FA5"
LIGHT = "#EDF2F8"
LIGHTER = "#F7F9FC"
TEXT = "#111827"


def draw_box(ax, x, y, w, h, title, body="", fc=LIGHT, ec=DARK, lw=1.2, title_fs=8.5, body_fs=7.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=DARK)
        ax.text(x + w / 2, y + h - 0.44, body, ha="center", va="top", fontsize=body_fs, color=TEXT, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=DARK, linespacing=1.25)


def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.3, mutation_scale=11))


def make_figure3_eda(out_dir):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    draw_box(ax, 3.8, 3.9, 4.4, 0.9, "Exploratory Data Analysis", fc=LIGHT, ec=DARK, lw=1.3, title_fs=9.5)
    ax.plot([6.0, 6.0], [3.88, 3.35], color=DARK, lw=1.3)
    ax.plot([1.45, 10.55], [3.35, 3.35], color=DARK, lw=1.3)
    for xm in [1.45, 4.48, 7.52, 10.55]:
        draw_arrow(ax, xm, 3.35, xm, 2.85)

    steps = [
        "Check the distribution\nof the target variable,\nmissing values and\nduplicate values.",
        "Visualize the trend\nusing 7-day and\n30-day rolling\naverages.",
        "Test stationarity\nusing the ADF\nand KPSS tests.",
        "Compare weekly\ntraffic patterns\nacross days\nof the week.",
    ]
    xs = [0.2, 3.23, 6.27, 9.3]
    for i, (bx, txt) in enumerate(zip(xs, steps)):
        patch = FancyBboxPatch((bx, 0.45), 2.5, 2.35, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=LIGHTER, edgecolor=DARK, linewidth=1.1)
        ax.add_patch(patch)
        ax.text(bx + 1.25, 1.625, txt, ha="center", va="center", fontsize=7.6, color=TEXT, linespacing=1.35)
        if i < 3:
            draw_arrow(ax, bx + 2.54, 1.625, xs[i + 1] - 0.04, 1.625)

    plt.tight_layout(pad=0.15)
    plt.savefig(out_dir / "Figure 3.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_figure4_preprocessing(out_dir):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    draw_box(ax, 0.2, 4.1, 2.8, 1.65, "1. Parse & Sort", "Convert date to datetime;\nsort chronologically.\n(Wikipedia: sum available\npages per day)", fc=LIGHT)
    draw_arrow(ax, 3.05, 4.92, 3.55, 4.92)
    draw_box(ax, 3.6, 4.1, 2.8, 1.65, "2. Train / Test Split", "Chronological 80:20 split\n(no shuffling):\nWiki 642/161, Edu 1733/434,\nE-Com 1506/377", fc=LIGHT)
    draw_arrow(ax, 6.45, 4.92, 6.95, 4.92)
    draw_box(ax, 7.0, 4.1, 2.8, 1.65, "3. Fit / Validation Split", "Split training set 80:20\ninto fit & validation parts\n(used only for tuning\nand hybrid weights)", fc=LIGHT)

    ax.plot([8.4, 8.4], [4.05, 3.45], color=DARK, lw=1.3)
    ax.plot([1.6, 8.4], [3.45, 3.45], color=DARK, lw=1.3)
    for x_mid in [1.6, 5.0, 8.4]:
        draw_arrow(ax, x_mid, 3.45, x_mid, 2.95)

    draw_box(ax, 0.2, 0.45, 2.8, 2.45, "4a. Statistical Models", "ARIMA, SARIMA,\nHolt-Winters, Prophet\n\nUse raw daily series\n(no external scaling;\ndifferencing tuned in fit/val)", fc=LIGHTER, ec=MID)
    draw_box(ax, 3.4, 0.45, 3.2, 2.45, "4b. Machine Learning", "Random Forest, XGBoost\n\nLags: 1, 2, 3, 7, 14, 21, 28\nRolling mean & std (7, 14, 28 d\non past values only)\n+ calendar features", fc=LIGHTER, ec=MID)
    draw_box(ax, 7.0, 0.45, 2.8, 2.45, "4c. Deep Learning", "GRU, LSTM\n\nMin-Max scaling fitted on\npast data only (refit at\neach retraining) +\nlookback windows", fc=LIGHTER, ec=MID)

    plt.tight_layout(pad=0.2)
    plt.savefig(out_dir / "Figure 4.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_figure14_overall_workflow(out_dir):
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 9.0)
    ax.axis("off")

    y_mid = 4.5
    ax.annotate("", xy=(15.7, y_mid), xytext=(0.3, y_mid), arrowprops=dict(arrowstyle="-|>", color=MID, lw=3.0, mutation_scale=18))

    stages = [
        (1.3, True, "1. Datasets", "Wikipedia: 145,063 pages,\n803 days (daily total).\nEducation: 2,167 days.\nE-Commerce: 1,883 days."),
        (3.5, False, "2. Exploratory Analysis", "Trend & seasonality;\nADF & KPSS stationarity;\noutliers & distributions;\nvariable correlations."),
        (5.7, True, "3. Preprocessing", "Missing & duplicate checks;\n80:20 train-test & fit-val splits;\nlag, rolling, calendar features;\nMin-Max scaling for DL."),
        (7.9, False, "4. Model Selection", "Hyperparameters tuned using\ntraining period only (fit + val);\ntest period is never used."),
        (10.1, True, "5. Models", "Stat: ARIMA, SARIMA, HW, Prophet.\nML: RF, XGB.  DL: GRU, LSTM.\nBaselines: Naive, Seasonal Naive.\nHybrid: val-weighted best/family."),
        (12.3, False, "6. Evaluation", "Expanding 1-step test forecasts\n(daily refit; DL every 30 d).\nMAE, RMSE, MAPE, R2;\nDiebold-Mariano + Holm."),
        (14.4, True, "7. Additional Analyses", "Time blocks & volatile days;\nE-Commerce spike study;\nWiki fixed-pages check;\n30-day multi-step & projections."),
    ]
    for x, is_top, title, body in stages:
        ax.add_patch(Circle((x, y_mid), 0.14, facecolor=DARK, edgecolor="white", lw=1.2, zorder=5))
        box_w, box_h = 3.10, 2.45
        bx = max(0.05, min(15.95 - box_w, x - box_w / 2))
        if is_top:
            by = 5.45
            ax.plot([x, x], [y_mid + 0.14, by], color=DARK, lw=1.2)
        else:
            by = 1.10
            ax.plot([x, x], [y_mid - 0.14, by + box_h], color=DARK, lw=1.2)
        draw_box(ax, bx, by, box_w, box_h, title, body, fc=LIGHT if is_top else LIGHTER, ec=DARK, lw=1.1, title_fs=8.0, body_fs=6.5)

    plt.tight_layout(pad=0.15)
    plt.savefig(out_dir / "Figure 14.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_figure15_detailed_preprocessing(out_dir):
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    g1 = FancyBboxPatch((0.2, 6.25), 15.6, 3.9, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor="#FAFCFE", edgecolor=MID, linewidth=1.1, linestyle="--")
    ax.add_patch(g1)
    ax.text(8.0, 9.85, "Common Preprocessing", ha="center", va="center", fontsize=9.0, fontweight="bold", color=DARK)

    common_steps = [
        ("1. Date & Aggregation", "Convert the date column to\ndatetime format and sort\nchronologically (for Wikipedia,\nsum the available pages of\neach day into one daily series)."),
        ("2. Data Quality", "Check for missing\nvalues and duplicates."),
        ("3. Train-Test Split", "Chronological train-test\nsplit (80:20, no shuffling)."),
        ("4. Fit-Validation Split", "Split the training part again,\n80:20, into a fit part and a\nvalidation part (used only\nto select settings)."),
    ]
    c_xs = [0.45, 4.3, 8.15, 12.0]
    c_w = 3.55
    for i, (bx, (ttl, bdy)) in enumerate(zip(c_xs, common_steps)):
        draw_box(ax, bx, 6.55, c_w, 2.9, ttl, bdy, fc=LIGHT, ec=DARK, lw=1.1, title_fs=7.8, body_fs=6.6)
        if i < 3:
            draw_arrow(ax, bx + c_w + 0.04, 8.0, c_xs[i + 1] - 0.04, 8.0)

    ax.plot([8.0, 8.0], [6.25, 5.75], color=DARK, lw=1.3)
    ax.plot([2.225, 13.775], [5.75, 5.75], color=DARK, lw=1.3)

    g2 = FancyBboxPatch((0.2, 0.25), 15.6, 5.1, boxstyle="round,pad=0.02,rounding_size=0.12", facecolor="#FAFCFE", edgecolor=MID, linewidth=1.1, linestyle="--")
    ax.add_patch(g2)
    ax.text(8.0, 5.05, "Model-wise Preprocessing", ha="center", va="center", fontsize=9.0, fontweight="bold", color=DARK)

    for xm in c_xs:
        draw_arrow(ax, xm + c_w / 2, 5.75, xm + c_w / 2, 4.65)

    model_boxes = [
        ("Statistical models\n(ARIMA, SARIMA, Holt-Winters)", "Use the raw daily series,\nwith no extra features."),
        ("Prophet", "Rename the columns\nto ds and y."),
        ("Machine learning models\n(Random Forest, XGBoost)", "Convert to a supervised format\nwith lag features (1, 2, 3, 7, 14, 21, 28),\nrolling mean and standard deviation\n(7, 14 and 28 days, computed on past\nvalues only) and calendar features\n(day of week, week of year, month,\nquarter; weekend indicator for\nEducational and E-Commerce);\nthe first 28 rows are dropped."),
        ("Deep learning models\n(GRU, LSTM)", "Min-Max scaling computed\non past data only, then\nsliding windows of past\nvalues as input."),
    ]
    for bx, (ttl, bdy) in zip(c_xs, model_boxes):
        patch = FancyBboxPatch((bx, 0.5), c_w, 4.1, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=LIGHTER, edgecolor=DARK, linewidth=1.1)
        ax.add_patch(patch)
        ax.text(bx + c_w / 2, 4.42, ttl, ha="center", va="top", fontsize=7.3, fontweight="bold", color=DARK, linespacing=1.2)
        bfs = 5.9 if "Machine learning" in ttl else 6.7
        y_body = 3.65 if "\n" in ttl else 3.85
        ax.text(bx + c_w / 2, y_body, bdy, ha="center", va="top", fontsize=bfs, color=TEXT, linespacing=1.28)

    plt.tight_layout(pad=0.15)
    plt.savefig(out_dir / "Figure 15.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_figure25_potential_applications(out_dir):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    draw_box(ax, 3.85, 3.65, 4.8, 0.95, "Potential Practical Applications", fc=LIGHT, ec=DARK, lw=1.3, title_fs=9.5)
    ax.plot([6.25, 6.25], [3.62, 3.0], color=DARK, lw=1.3)
    centers = [1.3, 3.775, 6.25, 8.725, 11.2]
    ax.plot([centers[0], centers[-1]], [3.0, 3.0], color=DARK, lw=1.3)
    for cx in centers:
        draw_arrow(ax, cx, 3.0, cx, 2.38)

    items = ["Resource\nallocation", "Maintenance\nscheduling", "Caching and\ncontent delivery", "User\nexperience", "Operational\ncost efficiency"]
    bw = 2.15
    for cx, txt in zip(centers, items):
        draw_box(ax, cx - bw / 2, 0.65, bw, 1.7, txt, fc=LIGHTER, ec=DARK, lw=1.1, title_fs=8.0)

    plt.tight_layout(pad=0.15)
    plt.savefig(out_dir / "Figure 25.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure3_eda(out_dir)
    make_figure4_preprocessing(out_dir)
    make_figure14_overall_workflow(out_dir)
    make_figure15_detailed_preprocessing(out_dir)
    make_figure25_potential_applications(out_dir)
    print(f"Diagrams saved to {out_dir}")


if __name__ == "__main__":
    main()
