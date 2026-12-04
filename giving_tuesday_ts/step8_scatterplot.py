"""
Giving Tuesday Time Series Project -- Step 8
Scatterplot of the weekly % Yes for Q11 (cleaned series, Step 3/6) by
week start date.

Input : q11_model_data_v2.csv
Output: fig_q11_scatter.png
Packages: pandas, matplotlib
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # draw to file, no screen needed
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_csv("q11_model_data_v2.csv", parse_dates=["week_start"])

# Overall % Yes from actual counts (same figure as Step 3: 20.92%)
overall = 100 * df["yes_actual"].sum() / df["total_actual"].sum()

# ---------------------------------------------------------------------------
# 2. Plot: one point per survey week
# ---------------------------------------------------------------------------
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#eeeeee"
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)

ax.scatter(df["week_start"], df["pct_yes"], s=36, color=BLUE,
           edgecolor="white", linewidth=1, zorder=3)

# Reference line at the overall average, labelled directly
ax.axhline(overall, color=MUTED, lw=1, ls="--", zorder=2)
ax.text(df["week_start"].max() + pd.Timedelta(days=6), overall + 0.6,
        f"average {overall:.1f}%", va="bottom", ha="left", fontsize=8, color=MUTED)

# Label only the highest and lowest weeks
for idx in [df["pct_yes"].idxmax(), df["pct_yes"].idxmin()]:
    d, v = df.loc[idx, "week_start"], df.loc[idx, "pct_yes"]
    ax.annotate(f"{d:%b %d}: {v:.1f}%", (d, v), textcoords="offset points",
                xytext=(8, 0), va="center", fontsize=8, color=INK)

# ---------------------------------------------------------------------------
# 3. Axes and styling
# ---------------------------------------------------------------------------
ax.set_ylim(0, 40)
ax.set_ylabel("% Yes", color=INK, fontsize=9)
ax.set_xlabel("Week start date (2026)", color=INK, fontsize=9)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.set_xlim(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-12-20"))
ax.set_title("Q11 Made a financial donation to a registered charity: "
             "% Yes by week (cleaned series)", fontsize=10, color=INK, loc="left")
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
for s in ["left", "bottom"]:
    ax.spines[s].set_color("#bbbbbb")
ax.grid(axis="y", color=GRID, zorder=0)
ax.tick_params(colors=MUTED, labelsize=8)
fig.tight_layout()
fig.savefig("fig_q11_scatter.png")
print(f"Saved fig_q11_scatter.png ({len(df)} weeks, overall {overall:.2f}%)")
