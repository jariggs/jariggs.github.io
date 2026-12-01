"""
Step 11 - Classical ("standard") multiplicative decomposition, compared
with the MSTL decompositions of Steps 9 (additive) and 10 (log-scale).

Input : data/daily_series_model.csv, data/decomposition_components.csv,
        data/decomposition_components_log.csv
Output: data/classical_multiplicative_daily.csv
        data/decomposition_method_comparison.csv
        fig15_classical_multiplicative.png  (the classical decomposition)
        fig16_decomposition_methods.png     (side-by-side comparison)

Classical multiplicative (statsmodels seasonal_decompose, model="multiplicative"):
    count = trend x seasonal index x remainder
  1. Trend   = centred moving average over one period (7 days for the
               daily series, 12 months for the monthly series).
  2. Seasonal index = average of count / trend for each position in the
               period (each weekday, or each month), scaled to average 1.
               ONE fixed set of indices is used for every year.
  3. Remainder = count / (trend x seasonal index).
It handles one seasonal period at a time, so it is run twice: daily data
with period 7 (weekly cycle) and monthly data with period 12 (yearly
cycle). It also refuses zero values, so +1 is added to the daily counts,
as in Step 10.
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf

BLUE, ORANGE, GREY, DARK = "#2a6fdb", "#c2410c", "#6b7280", "#123a7a"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
          "Oct", "Nov", "Dec"]

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D").astype(float)
add = pd.read_csv("data/decomposition_components.csv", parse_dates=["date"],
                  index_col="date")
lg = pd.read_csv("data/decomposition_components_log.csv", parse_dates=["date"],
                 index_col="date")

# ---------------------------------------------------------------------------
# 2. Classical multiplicative decompositions
# ---------------------------------------------------------------------------
try:
    seasonal_decompose(y, model="multiplicative", period=7)
except ValueError as err:                         # documents why +1 is used
    print(f"Without +1: {err}")

daily = seasonal_decompose(y + 1, model="multiplicative", period=7)
cd = pd.DataFrame({"observed_plus1": daily.observed, "trend": daily.trend,
                   "weekly_index": daily.seasonal, "remainder": daily.resid})
cd.to_csv("data/classical_multiplicative_daily.csv", float_format="%.5f")

monthly = seasonal_decompose(y.resample("MS").mean(), model="multiplicative",
                             period=12)

weekly_idx = (cd["weekly_index"].groupby(cd.index.dayofweek).first() - 1) * 100
monthly_idx = (monthly.seasonal.groupby(monthly.seasonal.index.month).first() - 1) * 100
print("Classical weekly index (% vs trend):", weekly_idx.round(1).to_list())
print("Classical monthly index (% vs trend):", monthly_idx.round(1).to_list())
print(f"Days with no trend/remainder at the ends: daily "
      f"{cd['trend'].isna().sum()}, monthly {monthly.trend.isna().sum()} months")

# ---------------------------------------------------------------------------
# 3. Comparison measures
# ---------------------------------------------------------------------------
eras = {"2005-2009": ("2005", "2009"), "2013-2019": ("2013", "2019"),
        "2020-2026": ("2020", "2026")}

# (a) Weekly pattern: classical (fixed) vs MSTL log (by era), in %
mstl_week = pd.DataFrame({e: (lg["weekly_factor"][a:b]
                              .groupby(lg[a:b].index.dayofweek).mean() - 1) * 100
                          for e, (a, b) in eras.items()}).set_axis(DAYS)

# (b) Misfit of a fixed weekly pattern: average classical remainder by
#     weekday in each era (0% = pattern fits that era)
R = cd["remainder"].dropna()
misfit = pd.DataFrame({e: (R[a:b].groupby(R[a:b].index.dayofweek).mean() - 1) * 100
                       for e, (a, b) in eras.items()}).set_axis(DAYS)
print("\nClassical remainder by weekday and era (%, 0 = fits):")
print(misfit.round(1).to_string())

# (c) Trend smoothness: typical day-to-day change in each trend
trend_change = {
    "Classical multiplicative (7-day MA)": cd["trend"].diff().abs().median(),
    "MSTL additive": add["trend"].diff().abs().median(),
    "MSTL log-scale": lg["trend"].diff().abs().median(),
}
print("\nMedian day-to-day change in trend (incidents/day):",
      {k: round(v, 4) for k, v in trend_change.items()})

# (d) Remainder autocorrelation at lags 1 and 7
r_acf = {
    "Classical multiplicative": acf(R, nlags=7, fft=True),
    "MSTL additive": acf(add["remainder"], nlags=7, fft=True),
    "MSTL log-scale": acf(lg["log_remainder"], nlags=7, fft=True),
}
print("Remainder ACF lag 1 / lag 7:",
      {k: (round(float(v[1]), 3), round(float(v[7]), 3)) for k, v in r_acf.items()})

# (e) Yearly pattern by month in %, three methods
yearly_cmp = pd.DataFrame({
    "Classical multiplicative (monthly)": monthly_idx.values,
    "MSTL log-scale": (lg["yearly_factor"].groupby(lg.index.month).mean() - 1).values * 100,
    "MSTL additive (as % of trend)": ((add["yearly"] / add["trend"])
                                      .groupby(add.index.month).mean()).values * 100,
}, index=MONTHS)
print("\nYearly effect by month (%):")
print(yearly_cmp.round(1).to_string())

# (f) Remainder spread by trend level (robust), classical
def robust_sd(s):
    s = s.dropna()
    return 1.4826 * np.median(np.abs(s - s.median()))
grp = pd.cut(add["trend"], [6, 9, 11, 13, 15, 17, 21])
spread = pd.DataFrame({
    "classical_multiplicative": np.log(cd["remainder"]).groupby(grp, observed=True).apply(robust_sd),
    "mstl_log": lg["log_remainder"].groupby(grp, observed=True).apply(robust_sd),
})
spread.index = spread.index.astype(str)
print("\nRemainder spread on the log scale, by trend level:")
print(spread.round(3).to_string())

summary = pd.DataFrame({
    "Classical multiplicative": [
        "count = T x S x R", "1 at a time (run twice)", "Fixed for all years",
        "7-day / 12-month moving average", f"{trend_change['Classical multiplicative (7-day MA)']:.3f}",
        f"{r_acf['Classical multiplicative'][1]:.2f}", "3 days / 6 months each end", "No (needs +1)"],
    "MSTL additive (Step 9)": [
        "count = T + S + R", "Weekly and yearly together", "Evolves slowly",
        "LOESS (smooth)", f"{trend_change['MSTL additive']:.3f}",
        f"{r_acf['MSTL additive'][1]:.2f}", "None", "Yes"],
    "MSTL log-scale (Step 10)": [
        "log(count+1) = T + S + R", "Weekly and yearly together", "Evolves slowly",
        "LOESS (smooth)", f"{trend_change['MSTL log-scale']:.3f}",
        f"{r_acf['MSTL log-scale'][1]:.2f}", "None", "Needs +1"],
}, index=["Model", "Seasonal periods", "Seasonal pattern", "Trend method",
          "Median daily trend change", "Remainder ACF lag 1", "Values lost",
          "Handles zero counts"])
summary.to_csv("data/decomposition_method_comparison.csv")
print("\n" + summary.to_string())

# ---------------------------------------------------------------------------
# 4. Figure 15 - the classical multiplicative decomposition (daily, period 7)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True,
                         gridspec_kw={"height_ratios": [2, 1.6, 1, 1.6]})
axes[0].scatter(y.index, y, s=3, color=GREY, alpha=0.5, linewidths=0)
axes[0].set_ylim(0, 45)
axes[0].set_title("(a) Observed daily incidents (y-axis capped at 45)", loc="left", fontsize=11)
axes[1].plot(cd.index, cd["trend"] - 1, color=ORANGE, linewidth=0.7)
axes[1].plot(lg.index, lg["trend"], color=DARK, linewidth=1.8, label="MSTL log-scale trend, for reference")
axes[1].legend(frameon=False, loc="upper right")
axes[1].set_ylim(0, None)
axes[1].set_title("(b) Trend: centred 7-day moving average (orange)", loc="left", fontsize=11)
axes[2].plot(cd.index, (cd["weekly_index"] - 1) * 100, color=BLUE, linewidth=0.6)
axes[2].set_title("(c) Weekly seasonal index (% vs trend) - the same 7 values repeated every week",
                  loc="left", fontsize=11)
axes[3].scatter(cd.index, (cd["remainder"] - 1) * 100, s=3, color=GREY, alpha=0.6, linewidths=0)
axes[3].set_ylim(-100, 200)
axes[3].set_title("(d) Remainder (% vs trend x weekly index; clipped at +200%)", loc="left", fontsize=11)
for ax, lab in zip(axes, ["Incidents / day", "Incidents / day", "% vs trend", "% vs fitted"]):
    ax.set_ylabel(lab)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if lab.startswith("%"):
        ax.axhline(0, color="#111827", linewidth=0.8)
axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlim(y.index.min(), y.index.max())
fig.suptitle("Classical multiplicative decomposition, daily series, period 7", fontsize=12)
fig.tight_layout()
fig.savefig("fig15_classical_multiplicative.png", dpi=150)

# ---------------------------------------------------------------------------
# 5. Figure 16 - method comparison (2 x 2)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
x = np.arange(7)

a = ax[0, 0]                     # weekly pattern: fixed vs evolving
a.bar(x - 0.3, weekly_idx.values, width=0.18, color=ORANGE,
      label="Classical (one fixed set)")
for i, (e, c) in enumerate(zip(mstl_week.columns, [DARK, BLUE, "#93b4ef"])):
    a.bar(x - 0.1 + i * 0.2, mstl_week[e], width=0.18, color=c, label=f"MSTL log, {e}")
a.axhline(0, color="#111827", linewidth=0.8)
a.set_xticks(x, DAYS)
a.set_ylabel("% vs trend")
a.set_title("(a) Weekly pattern: classical fixed index vs MSTL by period",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, ncol=2)

a = ax[0, 1]                     # misfit of the fixed pattern
for i, (e, c) in enumerate(zip(misfit.columns, [DARK, BLUE, "#93b4ef"])):
    a.bar(x + (i - 1) * 0.26, misfit[e], width=0.23, color=c, label=e)
a.axhline(0, color="#111827", linewidth=0.8)
a.set_xticks(x, DAYS)
a.set_ylabel("Average classical remainder (%)")
a.set_title("(b) Classical remainder by weekday: what the fixed index misses",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

a = ax[1, 0]                     # trend close-up
win = slice("2018-01-01", "2019-12-31")
a.plot(cd["trend"][win].index, cd["trend"][win] - 1, color=ORANGE, linewidth=1,
       label="Classical: 7-day moving average")
a.plot(add["trend"][win].index, add["trend"][win], color=GREY, linewidth=2,
       label="MSTL additive")
a.plot(lg["trend"][win].index, lg["trend"][win], color=DARK, linewidth=2,
       linestyle="--", label="MSTL log-scale")
a.set_ylabel("Incidents / day")
a.set_ylim(0, None)
a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
a.set_title("(c) Trend close-up, 2018-2019", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="lower left")

a = ax[1, 1]                     # yearly pattern, three methods
xm = np.arange(12)
for i, (col, c) in enumerate(zip(yearly_cmp.columns, [ORANGE, DARK, "#93b4ef"])):
    a.bar(xm + (i - 1) * 0.27, yearly_cmp[col], width=0.25, color=c, label=col)
a.axhline(0, color="#111827", linewidth=0.8)
a.set_xticks(xm, MONTHS)
a.set_ylabel("% vs trend")
a.set_title("(d) Yearly pattern by month, three methods", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="lower left")

for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig16_decomposition_methods.png", dpi=150)
print("\nSaved fig15_classical_multiplicative.png and fig16_decomposition_methods.png")
plt.show()
