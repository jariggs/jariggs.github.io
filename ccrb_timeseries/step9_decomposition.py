"""
Step 9 - Additive decomposition: trend + seasonal + remainder.

Input : data/daily_series_model.csv   (Step 8: 01/01/2000-08/31/2026)
        data/holiday_markers.csv      (Step 6: actual-date holidays)
Output: data/decomposition_components.csv
        fig10_decomposition.png           (observed, trend, weekly, yearly, remainder)
        fig11_decomposition_detail.png    (seasonal shapes and remainder checks)
        fig12_classical_monthly.png       (classical additive cross-check)

Additive model:   observed = trend + seasonal + remainder
The daily series has TWO seasonal cycles (Step 7): weekly (7 days) and
yearly (365 days). MSTL - Multiple Seasonal-Trend decomposition using LOESS
- extends the additive STL method to several seasonal periods, giving

    observed = trend + weekly seasonal + yearly seasonal + remainder

STL/MSTL lets each seasonal pattern change slowly over the years, which
matters here because the weekly swing is larger when the level is higher.

As a cross-check, the classical additive decomposition
(statsmodels seasonal_decompose, model="additive") is applied to the
MONTHLY series with period 12. Classical decomposition handles only one
seasonal period and keeps the seasonal pattern fixed for all years.
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.seasonal import MSTL, seasonal_decompose
from statsmodels.tsa.stattools import acf

BLUE, ORANGE, GREY, RED = "#2a6fdb", "#c2410c", "#9ca3af", "#b91c1c"

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D").astype(float)
markers = pd.read_csv("data/holiday_markers.csv", parse_dates=["date"],
                      index_col="date").reindex(y.index)

# ---------------------------------------------------------------------------
# 2. MSTL additive decomposition of the daily series
#    periods=(7, 365): weekly and yearly cycles, fitted in that order.
#    (365 rather than 365.25: STL needs a whole number of days; the
#    quarter-day drift is absorbed because the pattern may evolve.)
#    robust=True: STL down-weights extreme days when fitting the trend and
#    seasonal curves. Without it, the late-May/early-June 2020 protest
#    spike (up to 81 incidents/day) leaks into the yearly component and
#    adds a false bump around 30 May in every nearby year; with it, those
#    days stay in the remainder where they belong. (Takes ~30 seconds.)
# ---------------------------------------------------------------------------
res = MSTL(y, periods=(7, 365), stl_kwargs={"robust": True}).fit()
comp = pd.DataFrame({
    "observed": y,
    "trend": res.trend,
    "weekly": res.seasonal["seasonal_7"],
    "yearly": res.seasonal["seasonal_365"],
    "remainder": res.resid,
})
# Additive check: the four components add back to the data exactly
assert np.allclose(comp[["trend", "weekly", "yearly", "remainder"]].sum(axis=1),
                   comp["observed"])
comp.to_csv("data/decomposition_components.csv", float_format="%.4f")

# ---------------------------------------------------------------------------
# 3. How much does each component matter?
#    Strength (Hyndman & Athanasopoulos, 0 = none, 1 = very strong):
#        trend strength    = max(0, 1 - Var(R) / Var(T + R))
#        seasonal strength = max(0, 1 - Var(R) / Var(S + R))
# ---------------------------------------------------------------------------
T, W, Yr, R = comp["trend"], comp["weekly"], comp["yearly"], comp["remainder"]
strength = {
    "Trend": max(0, 1 - R.var() / (T + R).var()),
    "Weekly seasonal": max(0, 1 - R.var() / (W + R).var()),
    "Yearly seasonal": max(0, 1 - R.var() / (Yr + R).var()),
}
print("Component strength (0-1):")
for k, v in strength.items():
    print(f"  {k:16s} {v:.2f}")
print(f"\nVariance - observed {y.var():.1f}, trend {T.var():.1f}, weekly "
      f"{W.var():.1f}, yearly {Yr.var():.1f}, remainder {R.var():.1f}")
# For count data with pure random (Poisson) noise, variance = mean.
print(f"Mean daily count {y.mean():.1f} vs remainder variance {R.var():.1f}")

# ---------------------------------------------------------------------------
# 4. Seasonal shapes
#    Weekly: average weekly component per weekday, for three periods, to
#            show how the swing changes with the level.
#    Yearly: average yearly component by calendar month and by day of year.
# ---------------------------------------------------------------------------
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
eras = {"2005-2009 (trend about 19-20)": ("2005", "2009"),
        "2013-2019 (about 11-14)": ("2013", "2019"),
        "2020-2026 (about 8-14)": ("2020", "2026")}
weekly_by_era = pd.DataFrame({
    lab: W[a:b].groupby(W[a:b].index.dayofweek).mean() for lab, (a, b) in eras.items()})
weekly_by_era.index = days
print("\nWeekly component (incidents/day) by era:")
print(weekly_by_era.round(2).to_string())

yearly_by_month = Yr.groupby(Yr.index.month).mean()
print("\nYearly component by month:", yearly_by_month.round(2).to_list())

# Is additive appropriate? Compare the weekly swing (max - min weekday)
# with the trend level, year by year. If the swing grows in proportion to
# the level, the seasonality is closer to multiplicative.
swing = W.groupby(W.index.year).apply(
    lambda s: s.groupby(s.index.dayofweek).mean().agg(lambda v: v.max() - v.min()))
level = T.groupby(T.index.year).mean()
corr = np.corrcoef(swing, level)[0, 1]
ratio = (swing / level)
print(f"\nWeekly swing vs trend level, by year: correlation {corr:.2f}; "
      f"swing / level ranges {ratio.min():.2f}-{ratio.max():.2f}")

# ---------------------------------------------------------------------------
# 5. Remainder checks
#    - Distribution and autocorrelation (is anything systematic left?)
#    - Holidays are not modelled here, so their effects should appear in
#      the remainder: average remainder on each holiday.
# ---------------------------------------------------------------------------
r_acf = acf(R, nlags=28, fft=True)
print("\nRemainder ACF lags 1, 2, 7, 14:",
      [round(float(r_acf[k]), 3) for k in (1, 2, 7, 14)])
hol_cols = [c for c in markers.columns if c.startswith("hol_")]
hol_resid = pd.Series({c[4:].replace("_", " "): R[markers[c] == 1].mean()
                       for c in hol_cols}).sort_values()
print("\nMean remainder on holidays (incidents/day):")
print(hol_resid.round(1).to_string())
top = R.abs().sort_values(ascending=False).head(8)
print("\nLargest remainders:")
print(comp.loc[top.index, ["observed", "trend", "weekly", "yearly", "remainder"]]
      .round(1).to_string())

# ---------------------------------------------------------------------------
# 6. Figure 10 - the decomposition (5 stacked panels, shared x-axis)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(5, 1, figsize=(14, 14), sharex=True,
                         gridspec_kw={"height_ratios": [2.2, 1.5, 1.3, 1.3, 1.8]})
panels = [
    ("observed", "(a) Observed daily incidents", GREY),
    ("trend", "(b) Trend", ORANGE),
    ("weekly", "(c) Weekly seasonal component", BLUE),
    ("yearly", "(d) Yearly seasonal component", BLUE),
    ("remainder", "(e) Remainder (observed - trend - weekly - yearly)", GREY),
]
for ax, (col, title, color) in zip(axes, panels):
    if col in ("observed", "remainder"):
        ax.scatter(comp.index, comp[col], s=3, color="#6b7280", alpha=0.6,
                   linewidths=0)
    else:
        ax.plot(comp.index, comp[col], color=color, linewidth=0.6 if col != "trend" else 2)
    if col != "observed":
        ax.axhline(0, color="#111827", linewidth=0.8)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel("Incidents / day")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].plot(T.index, T, color=ORANGE, linewidth=1.5, label="Trend")
axes[0].legend(loc="upper right", frameon=False)
axes[0].set_ylim(0, 45)          # a few days above 45 (max 81) are clipped
axes[4].set_ylim(-20, 80)
for d, r in comp.loc[top.index[:3]].iterrows():
    axes[4].annotate(f"{d:%d %b %Y}", (d, r["remainder"]), xytext=(6, 0),
                     textcoords="offset points", fontsize=8, va="center")
axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlim(y.index.min(), y.index.max())
fig.suptitle("Additive MSTL decomposition of daily CCRB incidents, "
             "01/2000-08/2026 (each panel's scale differs)", fontsize=12)
fig.tight_layout()
fig.savefig("fig10_decomposition.png", dpi=150)

# ---------------------------------------------------------------------------
# 7. Figure 11 - seasonal shapes and remainder diagnostics (2 x 2)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

a = ax[0, 0]                                   # weekly shape by era
x = np.arange(7)
w = 0.26
for i, (lab, col) in enumerate(zip(weekly_by_era.columns,
                                   ["#123a7a", "#2a6fdb", "#93b4ef"])):
    a.bar(x + (i - 1) * w, weekly_by_era[lab], width=w - 0.03, color=col, label=lab)
a.axhline(0, color="#111827", linewidth=0.8)
a.set_xticks(x, days)
a.set_ylabel("Incidents / day vs. trend")
a.set_title("(a) Weekly component: average by weekday, three periods",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

a = ax[0, 1]                                   # yearly shape
doy = Yr.groupby(Yr.index.dayofyear).mean()
a.plot(doy.index, doy.values, color=BLUE, linewidth=1)
a.plot(doy.index, doy.rolling(15, center=True, min_periods=1).mean(),
       color=ORANGE, linewidth=2, label="15-day average")
a.axhline(0, color="#111827", linewidth=0.8)
month_starts = pd.date_range("2001-01-01", periods=12, freq="MS").dayofyear
a.set_xticks(month_starts, ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul",
                            "Aug", "Sep", "Oct", "Nov", "Dec"])
for d, lab in [(185, "4 Jul"), (359, "25 Dec")]:
    a.annotate(lab, (d, doy.loc[d]), xytext=(4, 4), textcoords="offset points",
               fontsize=8)
a.set_ylabel("Incidents / day vs. trend")
a.set_title("(b) Yearly component: average by day of year", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

a = ax[1, 0]                                   # remainder distribution
a.hist(R.clip(-20, 30), bins=100, color=GREY)
a.axvline(0, color="#111827", linewidth=0.8)
a.set_xlabel("Remainder (incidents/day; clipped at -20 and +30)")
a.set_ylabel("Number of days")
a.set_title(f"(c) Remainder distribution (sd {R.std():.1f}; "
            f"right tail = holidays and events)", loc="left", fontsize=11)

a = ax[1, 1]                                   # remainder ACF
lags = np.arange(1, 29)
a.vlines(lags, 0, r_acf[1:], color=BLUE, linewidth=1.5)
a.axhspan(-1.96 / np.sqrt(len(R)), 1.96 / np.sqrt(len(R)), color="#e5e7eb")
a.axhline(0, color="#111827", linewidth=0.8)
for k in range(7, 29, 7):
    a.axvline(k, color=ORANGE, linestyle=":", linewidth=0.8)
a.set_xlabel("Lag (days)")
a.set_ylabel("Autocorrelation")
a.set_title("(d) Autocorrelation of the remainder", loc="left", fontsize=11)

for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig11_decomposition_detail.png", dpi=150)

# ---------------------------------------------------------------------------
# 8. Cross-check: classical additive decomposition of the MONTHLY series
#    Monthly mean incidents per day, period = 12 months. The trend is a
#    centred 12-month moving average, so the first and last 6 months
#    have no trend or remainder.
# ---------------------------------------------------------------------------
monthly = y.resample("MS").mean()
classic = seasonal_decompose(monthly, model="additive", period=12)
print("\nClassical monthly seasonal effect (incidents/day):",
      classic.seasonal.iloc[:12].round(2).to_list())

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
for a, (s, title, color) in zip(axes, [
        (classic.observed, "(a) Observed: monthly mean incidents per day", GREY),
        (classic.trend, "(b) Trend (centred 12-month moving average)", ORANGE),
        (classic.seasonal, "(c) Seasonal (same 12-month pattern every year)", BLUE),
        (classic.resid, "(d) Remainder", GREY)]):
    if title.startswith("(d)"):
        a.scatter(s.index, s.values, s=10, color=color)
        a.axhline(0, color="#111827", linewidth=0.8)
    else:
        a.plot(s.index, s.values, color=color if color != GREY else "#4b5563",
               linewidth=1.8 if title.startswith("(b)") else 1.2)
    a.set_title(title, loc="left", fontsize=11)
    a.set_ylabel("Incidents / day")
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.spines[["top", "right"]].set_visible(False)
axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[-1].set_xlim(monthly.index.min(), monthly.index.max())
fig.suptitle("Classical additive decomposition, monthly series (cross-check)",
             fontsize=12)
fig.tight_layout()
fig.savefig("fig12_classical_monthly.png", dpi=150)
print("\nSaved fig10_decomposition.png, fig11_decomposition_detail.png, "
      "fig12_classical_monthly.png")
plt.show()
