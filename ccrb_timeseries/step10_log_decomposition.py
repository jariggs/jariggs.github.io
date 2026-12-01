"""
Step 10 - Log-scale (multiplicative) decomposition, compared with Step 9.

Input : data/daily_series_model.csv       (Step 8)
        data/decomposition_components.csv (Step 9, additive)
        data/holiday_markers.csv          (Step 6)
Output: data/decomposition_components_log.csv
        data/additive_vs_multiplicative.csv
        fig13_log_decomposition.png       (multiplicative components)
        fig14_additive_vs_multiplicative.png

Multiplicative model:
    count + 1 = trend x weekly factor x yearly factor x remainder factor
Taking logs turns it into an additive model,
    log(count + 1) = log-trend + log-weekly + log-yearly + log-remainder,
which is decomposed with the same robust MSTL as Step 9. Converting back
with exp() gives factors: a weekly factor of 0.80 means "20% below the
trend". The +1 is needed because log(0) is undefined (1 day has 0
incidents); with an average of about 14 per day it barely affects results.

Which form fits better? Two checks:
  A. Seasonal stability: if the seasonality really is multiplicative, the
     weekly swing in % should stay constant while the level changes, but
     the additive swing (in incidents) should rise and fall with the level.
  B. Remainder spread vs level: the right form leaves a remainder whose
     spread does not depend on the level of the series. Spread is measured
     robustly (median absolute deviation x 1.4826) so events such as the
     2020 protests do not dominate.
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.seasonal import MSTL

BLUE, ORANGE, GREY = "#2a6fdb", "#c2410c", "#6b7280"
y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D").astype(float)
add = pd.read_csv("data/decomposition_components.csv", parse_dates=["date"],
                  index_col="date")
markers = pd.read_csv("data/holiday_markers.csv", parse_dates=["date"],
                      index_col="date").reindex(y.index)
print(f"Days with 0 incidents: {(y == 0).sum()}")

# ---------------------------------------------------------------------------
# 2. Robust MSTL on log(count + 1)
# ---------------------------------------------------------------------------
res = MSTL(np.log(y + 1), periods=(7, 365), stl_kwargs={"robust": True}).fit()
logc = pd.DataFrame({"log_observed": np.log(y + 1), "log_trend": res.trend,
                     "log_weekly": res.seasonal["seasonal_7"],
                     "log_yearly": res.seasonal["seasonal_365"],
                     "log_remainder": res.resid})
mult = pd.DataFrame({                      # back on the count scale
    "observed": y,
    "trend": np.exp(logc["log_trend"]) - 1,           # incidents per day
    "weekly_factor": np.exp(logc["log_weekly"]),      # 1.00 = no effect
    "yearly_factor": np.exp(logc["log_yearly"]),
    "remainder_factor": np.exp(logc["log_remainder"]),
})
# Multiplicative check: the factors multiply back to count + 1 exactly
assert np.allclose((mult["trend"] + 1) * mult["weekly_factor"] *
                   mult["yearly_factor"] * mult["remainder_factor"], y + 1)
pd.concat([logc, mult.drop(columns="observed")], axis=1).to_csv(
    "data/decomposition_components_log.csv", float_format="%.5f")

# Component strength on the log scale (same formula as Step 9)
T, W, Yr, R = (logc[c] for c in ["log_trend", "log_weekly", "log_yearly",
                                 "log_remainder"])
strength_log = {"Trend": 1 - R.var() / (T + R).var(),
                "Weekly": 1 - R.var() / (W + R).var(),
                "Yearly": 1 - R.var() / (Yr + R).var()}
Ra = add["remainder"]
strength_add = {"Trend": 1 - Ra.var() / (add["trend"] + Ra).var(),
                "Weekly": 1 - Ra.var() / (add["weekly"] + Ra).var(),
                "Yearly": 1 - Ra.var() / (add["yearly"] + Ra).var()}
print("\nComponent strength  additive / multiplicative:")
for k in strength_log:
    print(f"  {k:7s} {strength_add[k]:.2f} / {strength_log[k]:.2f}")

# ---------------------------------------------------------------------------
# 3. Check A - weekly seasonal stability
#    Per year: weekly swing = highest minus lowest weekday average.
#    Additive swing in incidents/day; multiplicative swing in % of trend.
# ---------------------------------------------------------------------------
def weekday_profile(s):
    return s.groupby(s.index.dayofweek).mean()

years = sorted(set(y.index.year))
level = add["trend"].groupby(add.index.year).mean()
swing_add = add["weekly"].groupby(add.index.year).apply(
    lambda s: np.ptp(weekday_profile(s)))
swing_mult = (mult["weekly_factor"]).groupby(mult.index.year).apply(
    lambda s: np.ptp(weekday_profile(s)) * 100)
stab = pd.DataFrame({"trend_level": level, "swing_additive": swing_add,
                     "swing_multiplicative_pct": swing_mult})
checkA = {
    "corr_swing_level_additive": np.corrcoef(swing_add, level)[0, 1],
    "corr_swing_level_multiplicative": np.corrcoef(swing_mult, level)[0, 1],
    "cv_swing_additive": swing_add.std() / swing_add.mean(),
    "cv_swing_multiplicative": swing_mult.std() / swing_mult.mean(),
}
print("\nCheck A - weekly swing vs level (lower = more stable):")
for k, v in checkA.items():
    print(f"  {k:34s} {v:.2f}")

days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
eras = {"2005-2009": ("2005", "2009"), "2013-2019": ("2013", "2019"),
        "2020-2026": ("2020", "2026")}
wk_mult = pd.DataFrame({e: (weekday_profile(mult["weekly_factor"][a:b]) - 1) * 100
                        for e, (a, b) in eras.items()}, ).set_axis(days)
wk_add_pct = pd.DataFrame({e: weekday_profile(add["weekly"][a:b]) /
                           add["trend"][a:b].mean() * 100
                           for e, (a, b) in eras.items()}).set_axis(days)
wk_add = pd.DataFrame({e: weekday_profile(add["weekly"][a:b])
                       for e, (a, b) in eras.items()}).set_axis(days)
print("\nMultiplicative weekly effect (% vs trend) by era:")
print(wk_mult.round(1).to_string())

# ---------------------------------------------------------------------------
# 4. Check B - remainder spread across trend levels
#    Days grouped by their trend level. For each group: robust spread of
#    the additive remainder (incidents/day) and of the log remainder.
#    Also shown: the spread expected from pure Poisson noise, sqrt(level),
#    where count variance equals the mean.
# ---------------------------------------------------------------------------
def robust_sd(s):
    return 1.4826 * np.median(np.abs(s - s.median()))

edges = [6, 9, 11, 13, 15, 17, 21]
grp = pd.cut(add["trend"], edges)
checkB = pd.DataFrame({
    "days": grp.value_counts().sort_index(),
    "mean_level": add["trend"].groupby(grp, observed=True).mean(),
    "spread_additive": Ra.groupby(grp, observed=True).apply(robust_sd),
    "spread_log": R.groupby(grp, observed=True).apply(robust_sd),
})
checkB["poisson_expected"] = np.sqrt(checkB["mean_level"])
checkB["additive_over_poisson"] = checkB["spread_additive"] / checkB["poisson_expected"]
checkB.index = checkB.index.astype(str)
print("\nCheck B - remainder spread by trend level:")
print(checkB.round(3).to_string())
corrB = {
    "corr_spread_level_additive": np.corrcoef(checkB["mean_level"], checkB["spread_additive"])[0, 1],
    "corr_spread_level_log": np.corrcoef(checkB["mean_level"], checkB["spread_log"])[0, 1],
}
print(corrB)

summary = pd.Series({**checkA, **corrB,
                     **{f"strength_{k.lower()}_additive": v for k, v in strength_add.items()},
                     **{f"strength_{k.lower()}_multiplicative": v for k, v in strength_log.items()}})
summary.to_csv("data/additive_vs_multiplicative.csv", header=["value"],
               float_format="%.4f")

# Yearly pattern by month, both as % of trend
yr_mult = (mult["yearly_factor"].groupby(mult.index.month).mean() - 1) * 100
yr_add_pct = (add["yearly"] / add["trend"]).groupby(add.index.month).mean() * 100
print("\nYearly effect by month (% of trend)  multiplicative:",
      yr_mult.round(1).to_list())
print("                                     additive / trend:",
      yr_add_pct.round(1).to_list())

# Holidays as % effects in the multiplicative remainder
hol_cols = [c for c in markers.columns if c.startswith("hol_")]
hol_pct = pd.Series({c[4:].replace("_", " "):
                     (mult["remainder_factor"][markers[c] == 1].mean() - 1) * 100
                     for c in hol_cols}).sort_values()
print("\nMean multiplicative remainder on holidays (%):")
print(hol_pct.round(0).to_string())

# ---------------------------------------------------------------------------
# 5. Figure 13 - multiplicative components on the original scale
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True,
                         gridspec_kw={"height_ratios": [2.2, 1.5, 1.3, 1.3, 1.8]})
axes[0].scatter(y.index, y, s=3, color=GREY, alpha=0.5, linewidths=0)
axes[0].plot(mult.index, mult["trend"], color=ORANGE, linewidth=1.5, label="Trend")
axes[0].set_ylim(0, 45)
axes[0].legend(loc="upper right", frameon=False)
axes[0].set_ylabel("Incidents / day")
axes[0].set_title("(a) Observed daily incidents (y-axis capped at 45)", loc="left", fontsize=11)
axes[1].plot(mult.index, mult["trend"], color=ORANGE, linewidth=2)
axes[1].set_ylim(0, None)
axes[1].set_ylabel("Incidents / day")
axes[1].set_title("(b) Trend (back-transformed, incidents per day)", loc="left", fontsize=11)
for ax, col, title in [(axes[2], "weekly_factor", "(c) Weekly factor"),
                       (axes[3], "yearly_factor", "(d) Yearly factor")]:
    ax.plot(mult.index, (mult[col] - 1) * 100, color=BLUE, linewidth=0.6)
    ax.axhline(0, color="#111827", linewidth=0.8)
    ax.set_ylabel("% vs trend")
    ax.set_title(title + " (% above or below trend)", loc="left", fontsize=11)
axes[4].scatter(mult.index, (mult["remainder_factor"] - 1) * 100, s=3,
                color=GREY, alpha=0.6, linewidths=0)
axes[4].axhline(0, color="#111827", linewidth=0.8)
axes[4].set_ylabel("% vs fitted")
axes[4].set_title("(e) Remainder factor (% above or below trend x weekly x yearly)",
                  loc="left", fontsize=11)
for ax in axes:
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlim(y.index.min(), y.index.max())
fig.suptitle("Multiplicative (log-scale) MSTL decomposition of daily CCRB "
             "incidents, 01/2000-08/2026", fontsize=12)
fig.tight_layout()
fig.savefig("fig13_log_decomposition.png", dpi=150)

# ---------------------------------------------------------------------------
# 6. Figure 14 - additive vs multiplicative, side by side
# ---------------------------------------------------------------------------
era_cols = ["#123a7a", "#2a6fdb", "#93b4ef"]
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

def era_bars(a, data, ylabel, title):
    x = np.arange(7)
    for i, (e, c) in enumerate(zip(data.columns, era_cols)):
        a.bar(x + (i - 1) * 0.26, data[e], width=0.23, color=c, label=e)
    a.axhline(0, color="#111827", linewidth=0.8)
    a.set_xticks(x, days)
    a.set_ylabel(ylabel)
    a.set_title(title, loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9)

era_bars(ax[0, 0], wk_add, "Incidents / day vs trend",
         "(a) Additive weekly effect by period (incidents/day)")
era_bars(ax[0, 1], wk_mult, "% vs trend",
         "(b) Multiplicative weekly effect by period (%)")

a = ax[1, 0]                                   # Check A scatter
# Both swings put on one scale: each divided by its own average, so 1.0 =
# that method's typical swing. A stable (level-independent) pattern lies
# flat around 1.0; one that tracks the level slopes upward.
a.scatter(level, swing_add / swing_add.mean(), color=ORANGE, s=30,
          label="Additive swing (incidents/day)")
a.scatter(level, swing_mult / swing_mult.mean(), color=BLUE, s=30, marker="s",
          label="Multiplicative swing (% of trend)")
for sw, col in [(swing_add, ORANGE), (swing_mult, BLUE)]:
    b1, b0 = np.polyfit(level, sw / sw.mean(), 1)      # straight-line fit
    xs = np.array([level.min(), level.max()])
    a.plot(xs, b0 + b1 * xs, color=col, linewidth=1.5)
a.axhline(1, color="#111827", linewidth=0.8)
a.set_xlabel("Average trend level that year (incidents/day)")
a.set_ylabel("Weekly swing (1.0 = method's average)")
a.set_ylim(0, None)
a.set_title(f"(c) Weekly swing vs level, one point per year\n"
            f"correlation: additive {checkA['corr_swing_level_additive']:.2f}, "
            f"multiplicative {checkA['corr_swing_level_multiplicative']:.2f}",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="lower right")

a = ax[1, 1]                                   # Check B: index both to lowest-level group
idx = checkB[["spread_additive", "spread_log", "poisson_expected"]]
idx = idx / idx.iloc[0]
a.plot(checkB["mean_level"], idx["spread_additive"], color=ORANGE, marker="o",
       linewidth=2, label="Additive remainder")
a.plot(checkB["mean_level"], idx["spread_log"], color=BLUE, marker="s",
       linewidth=2, label="Multiplicative (log) remainder")
a.plot(checkB["mean_level"], idx["poisson_expected"], color=GREY, linestyle="--",
       linewidth=1.5, label="Pure count (Poisson) noise")
a.axhline(1, color="#111827", linewidth=0.8)
a.set_xlabel("Trend level (incidents/day)")
a.set_ylabel("Remainder spread (1.0 = lowest-level group)")
a.set_title("(d) Remainder spread vs level (flat = spread is stable)",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig14_additive_vs_multiplicative.png", dpi=150)
print("\nSaved fig13_log_decomposition.png and fig14_additive_vs_multiplicative.png")
plt.show()
