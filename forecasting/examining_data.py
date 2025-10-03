import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from word2number import w2n

# --------- helpers ----------
LOCATION_COL_CANDIDATES = ["health_service_area", "HSA", "trajectory_id", "location_id"]
COL_RE = re.compile(r"^week_([a-z\- ]+)_(admits|beds)$", re.IGNORECASE)

def guess_location_col(df):
    for c in LOCATION_COL_CANDIDATES:
        if c in df.columns:
            return c
    return df.columns[0]

def word_to_int(week_word):
    return w2n.word_to_num(week_word.replace("-", " ").strip())

def reshape_weeks_wide_to_long(df, metrics=("admits","beds")):
    loc_col = guess_location_col(df)
    metrics = {m.lower() for m in metrics}
    parsed = []
    for col in df.columns:
        m = COL_RE.match(col)
        if m:
            week_word, metric = m.groups()
            metric = metric.lower()
            if metric in metrics:
                parsed.append((col, word_to_int(week_word), metric))
    if not parsed:
        raise ValueError("No week_*_(admits|beds) columns found.")

    base = df[[loc_col]].copy()
    rows = []
    for col, week_num, metric in parsed:
        tmp = base.copy()
        tmp["week"] = week_num
        tmp["metric"] = metric
        tmp["value"] = df[col].values
        rows.append(tmp)

    long_df = pd.concat(rows, ignore_index=True)
    long_df = long_df.sort_values([loc_col, "metric", "week"]).reset_index(drop=True)
    return long_df, loc_col

def apply_week_offset(long_df, offset_weeks=0):
    if offset_weeks:
        long_df = long_df.copy()
        long_df["week"] = long_df["week"] + int(offset_weeks)
    return long_df

def spaghetti(ax, long_df, loc_col, metric, color, alpha=0.25, lw=1.0, max_locations=None):
    d = long_df[long_df["metric"].str.lower() == metric.lower()]
    locs = d[loc_col].unique()
    if max_locations is not None and len(locs) > max_locations:
        rng = np.random.default_rng(123)
        locs = rng.choice(locs, size=max_locations, replace=False)
    for loc in locs:
        sub = d[d[loc_col] == loc].sort_values("week")
        ax.plot(sub["week"], sub["value"], color=color, alpha=alpha, linewidth=lw)

def four_panel_same_scales(dfA, dfB, offset_B_weeks=32, max_locations=None, alpha=0.25, lw=1.0):
    # Long forms
    longA, locA = reshape_weeks_wide_to_long(dfA, metrics=("admits","beds"))
    longB, locB = reshape_weeks_wide_to_long(dfB, metrics=("admits","beds"))
    longB_shift = apply_week_offset(longB, offset_weeks=offset_B_weeks)

    # Global x-range (after shift)
    global_min_x = min(longA["week"].min(), longB_shift["week"].min())
    global_max_x = max(longA["week"].max(), longB_shift["week"].max())

    # Column-wise y-ranges (same scale within each metric column)
    admits_all = pd.concat([
        longA[longA.metric=="admits"][["value"]],
        longB_shift[longB_shift.metric=="admits"][["value"]]
    ])
    beds_all = pd.concat([
        longA[longA.metric=="beds"][["value"]],
        longB_shift[longB_shift.metric=="beds"][["value"]]
    ])
    y_min_adm, y_max_adm = float(admits_all.value.min()), float(admits_all.value.max())
    y_min_bed, y_max_bed = float(beds_all.value.min()), float(beds_all.value.max())

    # A = non-shifted color scheme, B = shifted color scheme (consistent across top/bottom)
    colorA = "#1f77b4"  # A (non-shifted)
    colorB = "#ff7f0e"  # B (shifted)

    fig, axs = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    (ax_top_left,  ax_top_right)  = axs[0]
    (ax_bot_left,  ax_bot_right)  = axs[1]

    # Top row: Dataset A (non-shifted)
    spaghetti(ax_top_left,  longA, locA, "admits", color=colorA, alpha=alpha, lw=lw, max_locations=max_locations)
    spaghetti(ax_top_right, longA, locA, "beds",   color=colorA, alpha=alpha, lw=lw, max_locations=max_locations)
    ax_top_left.set_title("Dataset A — Admits (non-shifted)")
    ax_top_right.set_title("Dataset A — Beds (non-shifted)")

    # Bottom row: Dataset B (shifted)
    spaghetti(ax_bot_left,  longB_shift, locB, "admits", color=colorB, alpha=alpha, lw=lw, max_locations=max_locations)
    spaghetti(ax_bot_right, longB_shift, locB, "beds",   color=colorB, alpha=alpha, lw=lw, max_locations=max_locations)
    ax_bot_left.set_title(f"Dataset B — Admits (shifted +{offset_B_weeks})")
    ax_bot_right.set_title(f"Dataset B — Beds (shifted +{offset_B_weeks})")

    # X and Y scales
    for ax in (ax_top_left, ax_top_right, ax_bot_left, ax_bot_right):
        ax.set_xlim(global_min_x, global_max_x)
        ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)

    # Same y-scale within each column
    ax_top_left.set_ylim(y_min_adm, y_max_adm)
    ax_bot_left.set_ylim(y_min_adm, y_max_adm)
    ax_top_right.set_ylim(y_min_bed, y_max_bed)
    ax_bot_right.set_ylim(y_min_bed, y_max_bed)

    # Labels
    ax_bot_left.set_xlabel("Week")
    ax_bot_right.set_xlabel("Week")
    ax_top_left.set_ylabel("Admits per 100,000")
    ax_bot_left.set_ylabel("Admits per 100,000")
    ax_top_right.set_ylabel("Beds per 100,000")
    ax_bot_right.set_ylabel("Beds per 100,000")

    fig.suptitle("Spaghetti: Non-shifted (top) vs Shifted (bottom); Admits (left) vs Beds (right)", y=0.98)
    fig.tight_layout()
    plt.show()

if __name__ == "__main__":
    df1 = pd.read_csv("Actual_Data_Weekly/hsa_time_data_all_dates_weekly.csv") # 2021 Forecasting Data
    df2 = pd.read_csv("Actual_Data_Weekly/HSA_Weekly_All_Weeks.csv") # 2025 Forecasting Data

    four_panel_same_scales(df1, df2, offset_B_weeks=32, alpha=0.25, lw=1.0)