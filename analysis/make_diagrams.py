import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle, Polygon
import numpy as np

FONT_FAMILY = "DejaVu Sans"

PALETTE = {
    "navy":    {"edge": "#1B365D", "hdr": "#1B365D", "fill": "#F3F6FA", "text": "#0F172A"},
    "blue":    {"edge": "#1D4ED8", "hdr": "#2563EB", "fill": "#EFF6FF", "text": "#0F172A"},
    "teal":    {"edge": "#0F766E", "hdr": "#0D9488", "fill": "#F0FDFA", "text": "#0F172A"},
    "amber":   {"edge": "#B45309", "hdr": "#D97706", "fill": "#FFFBEB", "text": "#0F172A"},
    "plum":    {"edge": "#6D28D9", "hdr": "#7C3AED", "fill": "#F5F3FF", "text": "#0F172A"},
    "emerald": {"edge": "#15803D", "hdr": "#16A34A", "fill": "#F0FDF4", "text": "#0F172A"},
    "slate":   {"edge": "#334155", "hdr": "#334155", "fill": "#F8FAFC", "text": "#0F172A"},
}


def _new_fig(w_in, h_in, xlim, ylim):
    fig, ax = plt.subplots(figsize=(w_in, h_in), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    return fig, ax


def _shadow_box(ax, x, y, w, h, facecolor, edgecolor, lw=1.6, pad=0.0,
                rounding=0.14, shadow=True, linestyle="-", zorder=2):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.05, y - 0.06), w, h,
            boxstyle=f"round,pad={pad},rounding_size={rounding}",
            facecolor="#DCE3EC", edgecolor="none", alpha=0.65, zorder=zorder - 1
        )
        ax.add_patch(sh)
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=linestyle, zorder=zorder
    )
    ax.add_patch(box)
    return box


def _header_card(ax, x, y, w, h, hdr_h, title, body, theme,
                 title_fs=10.5, body_fs=9.4, badge=None,
                 body_ha="center", body_va="center", rounding=0.14):
    c = PALETTE[theme]
    _shadow_box(ax, x, y, w, h, facecolor=c["fill"], edgecolor=c["edge"],
                lw=1.7, rounding=rounding, shadow=True, zorder=2)
    hdr_box = FancyBboxPatch(
        (x + 0.015, y + h - hdr_h), w - 0.03, hdr_h - 0.015,
        boxstyle=f"round,pad=0.0,rounding_size={max(0.06, rounding * 0.7)}",
        facecolor=c["hdr"], edgecolor="none", zorder=3
    )
    ax.add_patch(hdr_box)
    sq = Rectangle((x + 0.015, y + h - hdr_h), w - 0.03, hdr_h * 0.38,
                   facecolor=c["hdr"], edgecolor="none", zorder=3)
    ax.add_patch(sq)

    if badge is not None:
        r = min(hdr_h * 0.32, 0.19)
        bx = x + 0.16 + r
        by = y + h - hdr_h / 2.0
        circ = Circle((bx, by), r, facecolor="white", edgecolor="none", zorder=4)
        ax.add_patch(circ)
        ax.text(bx, by, str(badge), ha="center", va="center",
                fontsize=max(8.5, title_fs - 1.0), fontweight="bold",
                color=c["hdr"], family=FONT_FAMILY, zorder=5)
        left_edge = bx + r + 0.08
        title_x = left_edge + (x + w - 0.10 - left_edge) / 2.0
    else:
        title_x = x + w / 2.0

    ax.text(title_x, y + h - hdr_h / 2.0, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color="white", family=FONT_FAMILY, zorder=4, linespacing=1.12)

    if body:
        bx_pos = x + w / 2.0 if body_ha == "center" else x + 0.18
        by_pos = y + (h - hdr_h) / 2.0 if body_va == "center" else y + h - hdr_h - 0.14
        ax.text(bx_pos, by_pos, body,
                ha=body_ha, va=body_va, fontsize=body_fs,
                color=c["text"], family=FONT_FAMILY, linespacing=1.28, zorder=4)


def _arrow(ax, p1, p2, color="#1B365D", lw=1.8, ms=13):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=0.55,head_width=0.35",
        mutation_scale=ms, linewidth=lw, color=color, zorder=5
    )
    ax.add_patch(arr)


def _save(fig, out_dir, name):
    out = out_dir / name
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)


def make_figure1_traffic_types(out_dir):
    fig, ax = _new_fig(10.4, 4.9, (0, 12.6), (0, 5.7))

    _shadow_box(ax, 3.85, 4.76, 4.9, 0.72, facecolor="#1B365D", edgecolor="#0F2342",
                lw=1.8, rounding=0.14, shadow=True, zorder=3)
    ax.text(6.3, 5.12, "Types of Website Traffic", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="white", family=FONT_FAMILY, zorder=4)

    cols = [
        ("By source /\norigin", "blue",
         "1. Organic traffic\n2. Direct traffic\n3. Referral traffic\n4. Social traffic"),
        ("By visitor\nbehaviour", "teal",
         "1. New visitor traffic\n2. Returning visitor\n    traffic\n3. Bounce traffic\n4. Bot / crawler traffic"),
        ("By device /\nplatform", "amber",
         "1. Desktop traffic\n2. Mobile traffic\n3. Tablet traffic\n4. App-based traffic"),
        ("By temporal\npattern", "plum",
         "1. Regular / baseline\n    traffic\n2. Seasonal traffic\n3. Event-driven traffic\n4. Anomalous / attack\n    traffic"),
    ]

    xs = [0.22, 3.31, 6.40, 9.49]
    w = 2.89
    cat_y, cat_h = 3.32, 0.90
    list_y, list_h = 0.22, 2.62

    bus_y = 4.46
    ax.plot([6.3, 6.3], [4.76, bus_y], color="#1B365D", lw=1.8, zorder=2)
    ax.plot([xs[0] + w / 2, xs[-1] + w / 2], [bus_y, bus_y], color="#1B365D", lw=1.8, zorder=2)

    for x, (cat_title, theme, items) in zip(xs, cols):
        cx = x + w / 2
        c = PALETTE[theme]
        _arrow(ax, (cx, bus_y), (cx, cat_y + cat_h + 0.02), color="#1B365D", lw=1.7)

        _shadow_box(ax, x, cat_y, w, cat_h, facecolor=c["hdr"], edgecolor=c["edge"],
                    lw=1.6, rounding=0.12, shadow=True, zorder=3)
        ax.text(cx, cat_y + cat_h / 2, cat_title, ha="center", va="center",
                fontsize=11.0, fontweight="bold", color="white",
                family=FONT_FAMILY, linespacing=1.18, zorder=4)

        _arrow(ax, (cx, cat_y), (cx, list_y + list_h + 0.02), color=c["edge"], lw=1.7)

        _shadow_box(ax, x, list_y, w, list_h, facecolor=c["fill"], edgecolor=c["edge"],
                    lw=1.7, rounding=0.18, shadow=True, zorder=2)
        ax.text(x + 0.18, list_y + list_h - 0.20, items,
                ha="left", va="top", fontsize=9.8,
                color=c["text"], family=FONT_FAMILY, linespacing=1.42, zorder=4)

    _save(fig, out_dir, "Figure 1.png")


def make_figure2_traffic_patterns(out_dir):
    fig, ax = _new_fig(9.0, 4.4, (0, 11.0), (0, 5.1))

    _shadow_box(ax, 3.50, 4.12, 4.0, 0.78, facecolor="#1B365D", edgecolor="#0F2342",
                lw=1.8, rounding=0.16, shadow=True, zorder=3)
    ax.text(5.5, 4.51, "Web Traffic Patterns", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="white", family=FONT_FAMILY, zorder=4)

    nodes = [
        ("Trend", "Long Term Rise\nor Fall", "blue"),
        ("Seasonality", "Daily / Weekly\nCycles", "emerald"),
        ("Noise", "Random\nFluctuations", "amber"),
        ("Outliers", "Sudden\nSpikes", "plum"),
    ]
    xs = [0.22, 2.92, 5.62, 8.32]
    w = 2.46
    ny, nh = 1.85, 1.45

    _shadow_box(ax, 2.80, 0.20, 5.4, 0.82, facecolor="#EFF6FF", edgecolor="#1B365D",
                lw=2.0, rounding=0.16, shadow=True, zorder=3)
    ax.text(5.5, 0.61, "Dynamic, non-stationary traffic", ha="center", va="center",
            fontsize=12.0, fontweight="bold", color="#1B365D", family=FONT_FAMILY, zorder=4)

    for x, (title, sub, theme) in zip(xs, nodes):
        cx = x + w / 2
        _arrow(ax, (5.5 + (cx - 5.5) * 0.22, 4.12), (cx, ny + nh + 0.02), color="#1B365D", lw=1.7)
        _header_card(ax, x, ny, w, nh, hdr_h=0.52, title=title, body=sub,
                     theme=theme, title_fs=11.5, body_fs=10.2, rounding=0.14)
        _arrow(ax, (cx, ny), (5.5 + (cx - 5.5) * 0.28, 1.04), color=PALETTE[theme]["edge"], lw=1.7)

    _save(fig, out_dir, "Figure 2.png")


def make_figure3_eda(out_dir):
    fig, ax = _new_fig(10.4, 4.2, (0, 12.6), (0, 4.8))

    _shadow_box(ax, 3.85, 3.80, 4.9, 0.78, facecolor="#1B365D", edgecolor="#0F2342",
                lw=1.8, rounding=0.15, shadow=True, zorder=3)
    ax.text(6.3, 4.19, "Exploratory Data Analysis", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="white", family=FONT_FAMILY, zorder=4)

    steps = [
        ("Distribution &\nData Quality", "blue",
         "Check the distribution\nof the target variable,\nmissing values, and\nduplicate values."),
        ("Rolling Trend\nVisualization", "teal",
         "Visualize the trend\nusing 7-day and\n30-day rolling\naverages."),
        ("Stationarity\nTesting", "amber",
         "Test stationarity\nusing the ADF\nand KPSS\ntests."),
        ("Weekly Pattern\nComparison", "plum",
         "Compare weekly\ntraffic patterns\nacross days of\nthe week."),
    ]
    xs = [0.22, 3.32, 6.42, 9.52]
    w = 2.86
    by, bh = 0.24, 2.74

    bus_y = 3.44
    ax.plot([6.3, 6.3], [3.80, bus_y], color="#1B365D", lw=1.8, zorder=2)
    ax.plot([xs[0] + w / 2, xs[-1] + w / 2], [bus_y, bus_y], color="#1B365D", lw=1.8, zorder=2)

    for i, (x, (hdr, theme, body)) in enumerate(zip(xs, steps)):
        cx = x + w / 2
        _arrow(ax, (cx, bus_y), (cx, by + bh + 0.02), color="#1B365D", lw=1.7)
        _header_card(ax, x, by, w, bh, hdr_h=0.74, title=hdr, body=body,
                     theme=theme, title_fs=10.3, body_fs=9.8, badge=i + 1, rounding=0.14)
        if i < len(xs) - 1:
            _arrow(ax, (x + w + 0.02, by + bh * 0.40),
                   (xs[i + 1] - 0.02, by + bh * 0.40), color="#334155", lw=1.8)

    _save(fig, out_dir, "Figure 3.png")


def make_figure4_preprocessing(out_dir):
    fig, ax = _new_fig(9.6, 5.1, (0, 11.4), (0, 5.9))

    top_cards = [
        ("Parse & Sort", "navy",
         "Convert date to datetime;\nsort chronologically.\n(Wikipedia: sum available\npages per day)"),
        ("Train / Test Split", "navy",
         "Chronological 80:20 split\n(no shuffling):\nWiki 642/161, Edu 1733/434,\nE-Com 1506/377"),
        ("Fit / Validation Split", "navy",
         "Split training set 80:20\ninto fit & validation parts\n(used only for tuning\nand hybrid weights)"),
    ]
    xs = [0.22, 3.92, 7.62]
    w = 3.55
    ty, th = 3.56, 2.08

    for i, (x, (title, theme, body)) in enumerate(zip(xs, top_cards)):
        _header_card(ax, x, ty, w, th, hdr_h=0.56, title=title, body=body,
                     theme=theme, title_fs=11.0, body_fs=9.6, badge=i + 1, rounding=0.14)
        if i < 2:
            _arrow(ax, (x + w + 0.02, ty + th / 2), (xs[i + 1] - 0.02, ty + th / 2),
                   color="#1B365D", lw=1.9)

    bot_cards = [
        ("4a. Statistical Models", "blue",
         "ARIMA, SARIMA,\nHolt-Winters, Prophet\n\nUse raw daily series\n(no external scaling;\ndifferencing tuned in fit/val)"),
        ("4b. Machine Learning", "teal",
         "Random Forest, XGBoost\n\nLags: 1, 2, 3, 7, 14, 21, 28\nRolling mean & std (7, 14, 28 d\non past values only)\n+ calendar features"),
        ("4c. Deep Learning", "plum",
         "GRU, LSTM\n\nMin-Max scaling fitted on\npast data only (refit at\neach retraining) +\nlookback windows"),
    ]
    by, bh = 0.22, 2.52

    bus_y = 3.16
    src_x = xs[2] + w / 2
    ax.plot([src_x, src_x], [ty, bus_y], color="#1B365D", lw=1.9, zorder=2)
    ax.plot([xs[0] + w / 2, xs[-1] + w / 2], [bus_y, bus_y], color="#1B365D", lw=1.9, zorder=2)

    for x, (title, theme, body) in zip(xs, bot_cards):
        cx = x + w / 2
        _arrow(ax, (cx, bus_y), (cx, by + bh + 0.02), color="#1B365D", lw=1.8)
        _header_card(ax, x, by, w, bh, hdr_h=0.56, title=title, body=body,
                     theme=theme, title_fs=11.0, body_fs=9.5, rounding=0.14)

    _save(fig, out_dir, "Figure 4.png")


def make_figure14_overall_workflow(out_dir):
    fig, ax = _new_fig(12.2, 5.5, (0, 14.8), (0, 6.4))

    spine_y = 3.20
    spine = FancyArrowPatch(
        (0.25, spine_y), (14.55, spine_y),
        arrowstyle="-|>,head_length=0.65,head_width=0.4",
        mutation_scale=16, linewidth=3.4, color="#2563EB", zorder=2
    )
    ax.add_patch(spine)

    stages = [
        ("Datasets", "navy", True,
         "Wikipedia: 145,063 pages,\n803 days (daily total).\nEducation: 2,167 days.\nE-Commerce: 1,883 days."),
        ("Exploratory Analysis", "blue", False,
         "Trend & seasonality;\nADF & KPSS stationarity;\noutliers & distributions;\nvariable correlations."),
        ("Preprocessing", "teal", True,
         "Missing & duplicate checks;\n80:20 train-test & fit-val;\nlag, rolling, calendar features;\nMin-Max scaling for DL."),
        ("Model Selection", "amber", False,
         "Hyperparameters tuned using\ntraining period only (fit + val);\ntest period is never used."),
        ("Models", "emerald", True,
         "Stat: ARIMA, SARIMA, HW,\nProphet.  ML: RF, XGB.\nDL: GRU, LSTM.  Baselines:\nNaive, Seasonal Naive.\nHybrid: val-weighted."),
        ("Evaluation", "plum", False,
         "Expanding 1-step test forecasts\n(daily refit; DL every 30 d).\nMAE, RMSE, MAPE, R2;\nDiebold-Mariano + Holm."),
        ("Additional Analyses", "slate", True,
         "Time blocks & volatile days;\nE-Commerce spike study;\nWiki fixed-pages check;\n30-day multi-step & projections."),
    ]

    xs = np.linspace(1.45, 13.35, 7)
    top_w, bot_w = 3.30, 3.60
    top_y, top_h = 3.82, 2.28
    bot_y, bot_h = 0.24, 2.28

    for idx, (cx, (title, theme, is_top, body)) in enumerate(zip(xs, stages)):
        c = PALETTE[theme]
        w = top_w if is_top else bot_w
        bx = max(0.18, min(14.62 - w, cx - w / 2))

        node = Circle((cx, spine_y), 0.23, facecolor=c["hdr"], edgecolor="white", lw=2.2, zorder=6)
        ax.add_patch(node)
        ax.text(cx, spine_y, str(idx + 1), ha="center", va="center",
                fontsize=10.0, fontweight="bold", color="white", family=FONT_FAMILY, zorder=7)

        if is_top:
            ax.plot([cx, cx], [spine_y + 0.23, top_y], color=c["edge"], lw=2.0, zorder=3)
            _header_card(ax, bx, top_y, w, top_h, hdr_h=0.50, title=f"{idx + 1}. {title}",
                         body=body, theme=theme, title_fs=10.2, body_fs=8.9, rounding=0.13)
        else:
            ax.plot([cx, cx], [spine_y - 0.23, bot_y + bot_h], color=c["edge"], lw=2.0, zorder=3)
            _header_card(ax, bx, bot_y, w, bot_h, hdr_h=0.50, title=f"{idx + 1}. {title}",
                         body=body, theme=theme, title_fs=10.2, body_fs=8.9, rounding=0.13)

    _save(fig, out_dir, "Figure 14.png")


def make_figure15_detailed_preprocessing(out_dir):
    fig, ax = _new_fig(11.6, 6.4, (0, 13.8), (0, 7.5))

    _shadow_box(ax, 0.18, 4.30, 13.44, 2.98, facecolor="#F8FAFC", edgecolor="#1B365D",
                lw=1.6, rounding=0.16, shadow=False, linestyle="--", zorder=1)
    _shadow_box(ax, 4.90, 6.84, 4.0, 0.46, facecolor="#1B365D", edgecolor="none",
                lw=0, rounding=0.12, shadow=False, zorder=3)
    ax.text(6.9, 7.07, "Common Preprocessing", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="white", family=FONT_FAMILY, zorder=4)

    common = [
        ("Date &\nAggregation",
         "Convert date column to\ndatetime and sort\nchronologically (Wiki: sum\navailable pages per day)."),
        ("Data Quality",
         "Check for missing\nvalues and\nduplicates."),
        ("Train-Test Split",
         "Chronological\ntrain-test split\n(80:20, no shuffling)."),
        ("Fit-Validation\nSplit",
         "Split training part 80:20\ninto fit and validation\nparts (used only to\nselect settings)."),
    ]
    xs = [0.38, 3.74, 7.10, 10.46]
    w = 2.96
    cy, ch = 4.48, 2.18

    for i, (x, (title, body)) in enumerate(zip(xs, common)):
        _header_card(ax, x, cy, w, ch, hdr_h=0.58, title=title, body=body,
                     theme="navy", title_fs=10.0, body_fs=9.1, badge=i + 1, rounding=0.13)
        if i < 3:
            _arrow(ax, (x + w + 0.02, cy + ch / 2), (xs[i + 1] - 0.02, cy + ch / 2),
                   color="#1B365D", lw=1.8)

    _shadow_box(ax, 0.18, 0.18, 13.44, 3.56, facecolor="#F8FAFC", edgecolor="#1B365D",
                lw=1.6, rounding=0.16, shadow=False, linestyle="--", zorder=1)
    _shadow_box(ax, 4.70, 3.26, 4.4, 0.46, facecolor="#1B365D", edgecolor="none",
                lw=0, rounding=0.12, shadow=False, zorder=6)
    ax.text(6.9, 3.49, "Model-wise Preprocessing", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="white", family=FONT_FAMILY, zorder=7)

    _arrow(ax, (6.9, 4.30), (6.9, 3.74), color="#1B365D", lw=1.9)
    bus_y = 3.06
    ax.plot([6.9, 6.9], [3.26, bus_y], color="#1B365D", lw=1.9, zorder=2)
    ax.plot([xs[0] + w / 2, xs[-1] + w / 2], [bus_y, bus_y], color="#1B365D", lw=1.9, zorder=2)

    mw = [
        ("Statistical models\n(ARIMA, SARIMA, HW)", "blue",
         "Use the raw daily\nseries, with no\nextra features."),
        ("Prophet", "teal",
         "Rename the\ncolumns to\nds and y."),
        ("Machine learning\n(RF, XGBoost)", "amber",
         "Supervised format: lags\n(1, 2, 3, 7, 14, 21, 28),\nrolling mean & std (7, 14,\n28 d, past only), calendar\nfeatures (weekend for Edu &\nE-Com); drop first 28 rows."),
        ("Deep learning\n(GRU, LSTM)", "plum",
         "Min-Max scaling\ncomputed on past\ndata only, then\nsliding windows as\ninput."),
    ]
    by, bh = 0.36, 2.52

    for x, (title, theme, body) in zip(xs, mw):
        cx = x + w / 2
        _arrow(ax, (cx, bus_y), (cx, by + bh + 0.02), color="#1B365D", lw=1.8)
        _header_card(ax, x, by, w, bh, hdr_h=0.62, title=title, body=body,
                     theme=theme, title_fs=10.0, body_fs=9.0, rounding=0.13)

    _save(fig, out_dir, "Figure 15.png")


def _draw_icon(ax, kind, cx, cy, color):
    circ = Circle((cx, cy), 0.32, facecolor="white", edgecolor=color, lw=1.8, zorder=4)
    ax.add_patch(circ)
    if kind == "bars":
        for i, h in enumerate([0.14, 0.26, 0.20]):
            r = Rectangle((cx - 0.16 + i * 0.11, cy - 0.13), 0.08, h,
                          facecolor=color, edgecolor="none", zorder=5)
            ax.add_patch(r)
    elif kind == "clock":
        c2 = Circle((cx, cy), 0.17, facecolor="none", edgecolor=color, lw=1.8, zorder=5)
        ax.add_patch(c2)
        ax.plot([cx, cx], [cy, cy + 0.11], color=color, lw=1.8, zorder=5)
        ax.plot([cx, cx + 0.09], [cy, cy - 0.03], color=color, lw=1.8, zorder=5)
    elif kind == "layers":
        for dy in [0.09, 0.0, -0.09]:
            poly = Polygon([(cx, cy + dy + 0.07), (cx + 0.17, cy + dy),
                            (cx, cy + dy - 0.07), (cx - 0.17, cy + dy)],
                           facecolor=color if dy == 0.09 else "none",
                           edgecolor=color, lw=1.5, zorder=5)
            ax.add_patch(poly)
    elif kind == "user":
        head = Circle((cx, cy + 0.07), 0.08, facecolor=color, edgecolor="none", zorder=5)
        ax.add_patch(head)
        body = FancyBboxPatch((cx - 0.14, cy - 0.15), 0.28, 0.14,
                              boxstyle="round,pad=0.0,rounding_size=0.07",
                              facecolor=color, edgecolor="none", zorder=5)
        ax.add_patch(body)
    elif kind == "trend":
        ax.plot([cx - 0.16, cx - 0.04, cx + 0.04, cx + 0.16],
                [cy + 0.10, cy - 0.02, cy + 0.04, cy - 0.12],
                color=color, lw=2.0, zorder=5)
        ax.scatter([cx + 0.16], [cy - 0.12], color=color, s=22, zorder=6)


def make_figure25_potential_applications(out_dir):
    fig, ax = _new_fig(10.8, 4.0, (0, 12.8), (0, 4.5))

    _shadow_box(ax, 3.40, 3.50, 6.0, 0.78, facecolor="#1B365D", edgecolor="#0F2342",
                lw=1.8, rounding=0.15, shadow=True, zorder=3)
    ax.text(6.4, 3.89, "Potential Practical Applications", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="white", family=FONT_FAMILY, zorder=4)

    apps = [
        ("Resource\nallocation", "blue", "bars"),
        ("Maintenance\nscheduling", "teal", "clock"),
        ("Caching and\ncontent delivery", "amber", "layers"),
        ("User\nexperience", "emerald", "user"),
        ("Operational cost\nefficiency", "plum", "trend"),
    ]
    xs = [0.22, 2.71, 5.20, 7.69, 10.18]
    w = 2.38
    by, bh = 0.22, 2.42

    bus_y = 3.12
    ax.plot([6.4, 6.4], [3.50, bus_y], color="#1B365D", lw=1.8, zorder=2)
    ax.plot([xs[0] + w / 2, xs[-1] + w / 2], [bus_y, bus_y], color="#1B365D", lw=1.8, zorder=2)

    for x, (label, theme, icon) in zip(xs, apps):
        cx = x + w / 2
        c = PALETTE[theme]
        _arrow(ax, (cx, bus_y), (cx, by + bh + 0.02), color="#1B365D", lw=1.7)
        _shadow_box(ax, x, by, w, bh, facecolor=c["fill"], edgecolor=c["edge"],
                    lw=1.7, rounding=0.15, shadow=True, zorder=2)
        bar = FancyBboxPatch((x + 0.02, by + bh - 0.16), w - 0.04, 0.14,
                             boxstyle="round,pad=0.0,rounding_size=0.06",
                             facecolor=c["hdr"], edgecolor="none", zorder=3)
        ax.add_patch(bar)
        _draw_icon(ax, icon, cx, by + bh - 0.72, c["hdr"])
        ax.text(cx, by + 0.68, label, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=c["text"],
                family=FONT_FAMILY, linespacing=1.22, zorder=4)

    _save(fig, out_dir, "Figure 25.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results/figures")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    make_figure1_traffic_types(out_dir)
    make_figure2_traffic_patterns(out_dir)
    make_figure3_eda(out_dir)
    make_figure4_preprocessing(out_dir)
    make_figure14_overall_workflow(out_dir)
    make_figure15_detailed_preprocessing(out_dir)
    make_figure25_potential_applications(out_dir)
    print(f"Diagrams (Figures 1, 2, 3, 4, 14, 15, 25) saved to {out_dir}")


if __name__ == "__main__":
    main()
