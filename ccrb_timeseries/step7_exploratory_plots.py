"""
Step 7 - Exploratory plots: trend, seasonality, cycles, anomalies, shifts.

Input : data/daily_incident_counts.csv   (Step 3)
        data/expected_daily_counts.csv   (Step 4: same-weekday baseline)
        data/holiday_markers.csv         (Step 6: actual-date holidays)
Output: fig6_trend_shifts_anomalies.png  (daily series, monthly level with
                                          change points, anomaly scores)
        fig7_seasonality.png             (month-of-year, day-of-week,
                                          year x month heatmap)
        fig8_autocorrelation.png         (ACF: weekly and yearly cycles)
        data/change_points.csv, data/anomalies.csv
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from statsmodels.tsa.stattools import acf

# The most recent weeks are under-counted: complaints about recent incidents
# are still being filed when the data is pulled (Oct 2026 averages 3.6/day
# against 8.2 in Oct 2025). Days from this date on are shown shaded and are
# left out of the change-point search and the anomaly list.
INCOMPLETE_FROM = pd.Timestamp("2026-09-01")
ANOMALY_Z = 4.0        # |robust z| above this flags a day as anomalous
MIN_SEGMENT = 12       # change points: shortest segment, in months
MAX_SEGMENTS = 10

daily = pd.read_csv("data/daily_incident_counts.csv", parse_dates=["date"],
                    index_col="date")["incidents"]
expected = pd.read_csv("data/expected_daily_counts.csv", parse_dates=["date"],
                       index_col="date")["expected"]
markers = pd.read_csv("data/holiday_markers.csv", parse_dates=["date"],
                      index_col="date")
complete = daily[daily.index < INCOMPLETE_FROM]

# ---------------------------------------------------------------------------
# 2. TREND - rolling means of the daily series and monthly averages
#    - 30-day mean smooths out day-to-day noise and the weekly cycle
#    - 365-day mean also smooths out the yearly cycle, leaving the trend
#    center=True places each average in the middle of its window
# ---------------------------------------------------------------------------
roll30 = daily.rolling(30, center=True, min_periods=30).mean()
roll365 = daily.rolling(365, center=True, min_periods=365).mean()
monthly = complete.resample("MS").mean()          # mean incidents per day

# ---------------------------------------------------------------------------
# 3. SHIFTS - change points in the monthly level (binary segmentation)
#    Repeatedly split the series where a split most reduces the squared
#    error around segment means; keep a split only if the reduction beats a
#    BIC-style penalty. Noise variance is estimated robustly from
#    month-to-month differences so the trend itself does not inflate it.
# ---------------------------------------------------------------------------
def sse(x):
    return ((x - x.mean()) ** 2).sum()

def best_split(x, min_len):
    best, best_k = 0.0, None
    for k in range(min_len, len(x) - min_len + 1):
        gain = sse(x) - sse(x[:k]) - sse(x[k:])
        if gain > best:
            best, best_k = gain, k
    return best, best_k

y = monthly.to_numpy()
sigma2 = (np.median(np.abs(np.diff(y))) / 0.6745) ** 2 / 2
penalty = 2 * np.log(len(y)) * sigma2 * 3      # x3: favour clear shifts only
bounds = [0, len(y)]
while len(bounds) - 1 < MAX_SEGMENTS:
    cand = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        gain, k = best_split(y[a:b], MIN_SEGMENT)
        if k is not None and gain > penalty:
            cand.append((gain, a + k))
    if not cand:
        break
    bounds = sorted(bounds + [max(cand)[1]])

segments = pd.DataFrame({
    "start": monthly.index[bounds[:-1]],
    "end": monthly.index[[b - 1 for b in bounds[1:]]] + pd.offsets.MonthEnd(0),
    "mean_per_day": [y[a:b].mean() for a, b in zip(bounds[:-1], bounds[1:])],
})
segments["change_from_previous_%"] = segments["mean_per_day"].pct_change() * 100
segments.to_csv("data/change_points.csv", index=False, float_format="%.2f")
print("Level segments (change points):")
print(segments.to_string(index=False, float_format="%.1f"))

# ---------------------------------------------------------------------------
# 4. ANOMALIES - days far from their expected count
#    Expected count = Step 4's median of the same weekday +/-1-4 weeks,
#    which already removes trend, season and weekday. A Pearson-style
#    score (observed - expected) / sqrt(expected) is then standardised with
#    a robust (median/MAD) scale, so the anomalies themselves don't widen
#    the yardstick.
# ---------------------------------------------------------------------------
ok = expected.notna() & (expected > 0) & (daily.index < INCOMPLETE_FROM)
raw = ((daily - expected) / np.sqrt(expected))[ok]
mad = np.median(np.abs(raw - raw.median())) * 1.4826
z = (raw - raw.median()) / mad

anom = pd.DataFrame({"incidents": daily[ok], "expected": expected[ok],
                     "z": z})[z.abs() > ANOMALY_Z]
hol_cols = [c for c in markers.columns if c.startswith("hol_")]
anom["holiday"] = [", ".join(c[4:] for c in hol_cols if markers.at[d, c])
                   for d in anom.index]
anom = anom.sort_values("z", ascending=False)
anom.round(2).to_csv("data/anomalies.csv")
print(f"\nAnomalous days (|z| > {ANOMALY_Z}): {len(anom)} "
      f"({(anom.z > 0).sum()} high, {(anom.z < 0).sum()} low)")
print(anom.round(1).to_string())

# ---------------------------------------------------------------------------
# 5. Figure 6 - trend, shifts and anomalies (3 panels, shared x-axis)
# ---------------------------------------------------------------------------
BLUE, ORANGE, GREY, RED = "#2a6fdb", "#c2410c", "#9ca3af", "#b91c1c"
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
                         gridspec_kw={"height_ratios": [3, 2, 2]})

ax = axes[0]
ax.scatter(daily.index, daily.values, s=3, color=GREY, alpha=0.35,
           linewidths=0, label="Daily count")
ax.plot(roll30.index, roll30.values, color=BLUE, linewidth=1.2,
        label="30-day mean")
ax.plot(roll365.index, roll365.values, color=ORANGE, linewidth=2.2,
        label="365-day mean (trend)")
ax.set_ylabel("Incidents per day")
ax.set_ylim(0, 45)          # 4 days above 45 (max 81) are clipped here;
ax.set_title("(a) Daily incidents with 30-day and 365-day means "
             "(y-axis capped at 45)", loc="left", fontsize=11)
ax.legend(loc="upper right", frameon=False, ncol=3)

ax = axes[1]
ax.plot(monthly.index, monthly.values, color=BLUE, linewidth=1.2,
        marker="o", markersize=2.5, label="Monthly mean incidents per day")
for _, sgm in segments.iterrows():
    ax.hlines(sgm["mean_per_day"], sgm["start"], sgm["end"], color=ORANGE,
              linewidth=2.5)
    ax.text(sgm["start"] + (sgm["end"] - sgm["start"]) / 2,
            sgm["mean_per_day"] - 1.0, f"{sgm['mean_per_day']:.1f}",
            ha="center", va="top", fontsize=9, color="#111827",
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
for d in segments["start"].iloc[1:]:
    ax.axvline(d, color=ORANGE, linestyle="--", linewidth=1)
ax.plot([], [], color=ORANGE, linewidth=2.5, label="Segment mean (change points dashed)")
ax.set_ylabel("Mean incidents per day")
ax.set_title("(b) Monthly level and detected shifts", loc="left", fontsize=11)
ax.legend(loc="upper right", frameon=False, ncol=2)
ax.set_ylim(0, None)

ax = axes[2]
ax.scatter(z.index, z.values, s=3, color=GREY, alpha=0.4, linewidths=0)
hi, lo = anom[anom.z > 0], anom[anom.z < 0]
ax.scatter(hi.index, hi.z, s=18, color=RED, label=f"High anomaly (z > {ANOMALY_Z:g})")
ax.scatter(lo.index, lo.z, s=18, color=BLUE, label=f"Low anomaly (z < -{ANOMALY_Z:g})")
for thr in (ANOMALY_Z, -ANOMALY_Z):
    ax.axhline(thr, color="#6b7280", linestyle=":", linewidth=1)
# Label the largest anomalies, skipping any within 30 days of one already
# labelled so clustered days (e.g. late May-early June 2020) don't overlap
labelled = []
for d, r in anom.iterrows():
    if len(labelled) == 4:
        break
    if all(abs((d - l).days) > 30 for l in labelled):
        labelled.append(d)
        ax.annotate(f"{d:%d %b %Y}", (d, r.z), xytext=(6, 0),
                    textcoords="offset points", fontsize=8, va="center")
ax.set_ylabel("Robust z-score")
ax.set_title("(c) Anomaly score: each day vs. the same weekday in "
             "surrounding weeks", loc="left", fontsize=11)
ax.legend(loc="upper left", frameon=False, ncol=2)

for ax in axes:
    ax.axvspan(INCOMPLETE_FROM, daily.index.max(), color="#fde68a", alpha=0.5,
               linewidth=0)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].text(INCOMPLETE_FROM, 43, " still\n being\n filed", fontsize=8,
             va="top", color="#92400e")
axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[2].set_xlim(daily.index.min(), daily.index.max())
fig.tight_layout()
fig.savefig("fig6_trend_shifts_anomalies.png", dpi=150)

# ---------------------------------------------------------------------------
# 6. SEASONALITY
#    Each value is divided by its own year's mean, so the trend between
#    years does not masquerade as seasonality (an index of 1.10 = 10%
#    above that year's average). Only complete years 2000-2025 are used.
# ---------------------------------------------------------------------------
full = complete[complete.index.year <= 2025]
year_mean = full.groupby(full.index.year).transform("mean")
idx = full / year_mean

month_idx = idx.groupby([idx.index.year, idx.index.month]).mean().unstack()
dow_idx = idx.groupby([idx.index.year, idx.index.dayofweek]).mean().unstack()
ym = complete.groupby([complete.index.year, complete.index.month]).mean().unstack()

print("\nMonth-of-year index (median across years):")
print(month_idx.median().round(3).to_string())
print("\nDay-of-week index (median across years, 0 = Monday):")
print(dow_idx.median().round(3).to_string())

fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

def box(ax, data, labels, title):
    ax.boxplot([data[c].dropna() for c in data.columns], tick_labels=labels,
               widths=0.55, patch_artist=True, showfliers=True,
               boxprops=dict(facecolor="#dbe7fb", edgecolor=BLUE),
               medianprops=dict(color=ORANGE, linewidth=2),
               whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE),
               flierprops=dict(marker="o", markersize=3,
                               markerfacecolor=GREY, markeredgecolor="none"))
    ax.axhline(1, color="#111827", linewidth=1)
    ax.set_ylabel("Index (1.0 = that year's average day)")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

box(fig.add_subplot(gs[0, 0]), month_idx, months,
    "(a) Month of year (2000-2025; box = spread across years)")
box(fig.add_subplot(gs[0, 1]), dow_idx, days,
    "(b) Day of week (2000-2025)")

ax = fig.add_subplot(gs[1, :])
cmap = mcolors.LinearSegmentedColormap.from_list(
    "seq", ["#eef3fc", "#9dbbf0", "#2a6fdb", "#123a7a"])
im = ax.imshow(ym.to_numpy(float).T, aspect="auto", cmap=cmap)
ax.set_xticks(range(len(ym.index)), ym.index, rotation=90, fontsize=8.5)
ax.set_yticks(range(12), months)
ax.set_title("(c) Mean incidents per day by year and month "
             "(Sep-Oct 2026 incomplete, not shown)", loc="left", fontsize=11)
cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.01)
cb.set_label("Mean incidents per day")
fig.tight_layout()
fig.savefig("fig7_seasonality.png", dpi=150)

# ---------------------------------------------------------------------------
# 7. CYCLES - autocorrelation function (ACF)
#    (a) Daily series after removing the 365-day trend, lags 1-400 days:
#        peaks at multiples of 7 reveal the weekly cycle; a rise near 365
#        reveals the yearly cycle.
#    (b) Monthly series after removing a 12-month trend, lags 1-48 months:
#        peaks at 12, 24, 36 confirm the yearly cycle.
#    Shaded band = approximate 95% limits for "no autocorrelation".
# ---------------------------------------------------------------------------
detr_d = (complete - complete.rolling(365, center=True).mean()).dropna()
detr_m = (monthly - monthly.rolling(12, center=True).mean()).dropna()
acf_d = acf(detr_d, nlags=400, fft=True)
acf_m = acf(detr_m, nlags=48, fft=True)

fig, axes = plt.subplots(2, 1, figsize=(14, 8))
for ax, vals, n, unit, marks, title in [
        (axes[0], acf_d, len(detr_d), "days", [7, 14, 21, 28, 364],
         "(a) Daily series, trend removed: lags 1-400 days"),
        (axes[1], acf_m, len(detr_m), "months", [12, 24, 36, 48],
         "(b) Monthly series, trend removed: lags 1-48 months")]:
    lags = np.arange(len(vals))
    ax.vlines(lags[1:], 0, vals[1:], color=BLUE, linewidth=1)
    ax.axhspan(-1.96 / np.sqrt(n), 1.96 / np.sqrt(n), color="#e5e7eb")
    ax.axhline(0, color="#111827", linewidth=0.8)
    for m in marks:
        ax.annotate(f"{m}", (m, vals[m]), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=8, color=ORANGE)
    ax.set_xlabel(f"Lag ({unit})")
    ax.set_ylabel("Autocorrelation")
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("fig8_autocorrelation.png", dpi=150)
print("\nACF daily at lags 1, 7, 14, 364:",
      [round(acf_d[k], 3) for k in (1, 7, 14, 364)])
print("ACF monthly at lags 1, 6, 12, 24:", [round(acf_m[k], 3) for k in (1, 6, 12, 24)])
print("Saved fig6_trend_shifts_anomalies.png, fig7_seasonality.png, "
      "fig8_autocorrelation.png")
plt.show()
