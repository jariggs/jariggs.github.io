"""
Giving Tuesday Time Series Project -- Step 10
Additive trend + remainder decomposition of the weekly Q11 series
(no seasonal component; see Step 9):

    % Yes (week t) = trend(t) + remainder(t)

Trend   : robust LOESS (locally weighted regression with robustness
          iterations, so outlier weeks are down-weighted). The smoothing
          span is chosen by leave-one-out cross-validation.
Check   : a centred 13-week moving average as an alternative trend.
Remainder diagnostics: mean, spread, autocorrelation, normality and
          outlier weeks (robust z-score from the median absolute deviation).

Input : q11_model_data_v2.csv
Output: q11_trend_remainder.csv, step10_span_cv.csv, fig_q11_trend_remainder.png
Packages: pandas, numpy, scipy, statsmodels, matplotlib
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_csv("q11_model_data_v2.csv", parse_dates=["week_start"])
y = df["pct_yes"].to_numpy()
x = np.arange(len(y), dtype=float)        # week index 0..44 (evenly spaced)
N = len(y)
ROBUST_ITERS = 3                          # LOESS robustness iterations

# ---------------------------------------------------------------------------
# 2. Choose the LOESS span by leave-one-out cross-validation
#    For each span (fraction of the 45 weeks used in each local fit), drop
#    one week at a time, predict it from the rest, and record the error.
#    A flat line (the mean of the other weeks) is the benchmark.
# ---------------------------------------------------------------------------
fracs = [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
cv_rows = []
for frac in fracs:
    errs = []
    for i in range(N):
        keep = np.arange(N) != i
        pred = lowess(y[keep], x[keep], frac=frac, it=ROBUST_ITERS,
                      xvals=x[i:i + 1])[0]
        errs.append(y[i] - pred)
    errs = np.array(errs)
    cv_rows.append({"span_frac": frac, "span_weeks": round(frac * N),
                    "cv_rmse": np.sqrt(np.mean(errs ** 2))})
flat = np.array([y[i] - np.delete(y, i).mean() for i in range(N)])
cv_rows.append({"span_frac": np.nan, "span_weeks": np.nan,
                "cv_rmse": np.sqrt(np.mean(flat ** 2)), "note": "flat mean"})
cv = pd.DataFrame(cv_rows)
print(cv.round(3).to_string(index=False))
best = cv.dropna(subset=["span_frac"]).sort_values("cv_rmse").iloc[0]
FRAC = float(best["span_frac"])
print(f"Chosen span: {FRAC} (~{int(best['span_weeks'])} weeks), CV RMSE "
      f"{best['cv_rmse']:.3f} vs flat mean {cv['cv_rmse'].iloc[-1]:.3f}")

# ---------------------------------------------------------------------------
# 3. Decompose: trend from robust LOESS, remainder = data - trend
# ---------------------------------------------------------------------------
df["trend"] = lowess(y, x, frac=FRAC, it=ROBUST_ITERS, return_sorted=False)
df["remainder"] = df["pct_yes"] - df["trend"]
# Alternative trend for comparison: centred 13-week moving average
df["trend_ma13"] = df["pct_yes"].rolling(13, center=True).mean()

print(f"Trend range: {df['trend'].min():.2f}% to {df['trend'].max():.2f}% "
      f"(start {df['trend'].iloc[0]:.2f}%, end {df['trend'].iloc[-1]:.2f}%)")
print(f"13-week MA range: {df['trend_ma13'].min():.2f}% to {df['trend_ma13'].max():.2f}%")
print(f"Correlation LOESS vs MA13 trend: "
      f"{df[['trend', 'trend_ma13']].dropna().corr().iloc[0, 1]:.2f}")

# How much of the week-to-week variation does the trend explain?
var_share = np.var(df["trend"]) / np.var(df["pct_yes"])
print(f"Variance: total {np.var(y):.2f}, trend {np.var(df['trend']):.2f} "
      f"({100 * var_share:.1f}%), remainder {np.var(df['remainder']):.2f}")

# ---------------------------------------------------------------------------
# 4. Remainder diagnostics
# ---------------------------------------------------------------------------
rem = df["remainder"]
print(f"Remainder mean {rem.mean():.2f}, SD {rem.std():.2f}, "
      f"skewness {stats.skew(rem):.2f}")
print("Ljung-Box (lags 1, 4, 8):\n", acorr_ljungbox(rem, lags=[1, 4, 8]).round(3))
print(f"Shapiro-Wilk normality p = {stats.shapiro(rem).pvalue:.3f}")
# Robust z-score: (remainder - median) / (1.4826 x MAD); |z| > 3 = outlier
mad = stats.median_abs_deviation(rem, scale="normal")
df["robust_z"] = (rem - rem.median()) / mad
print("Weeks with |robust z| > 2.5:\n",
      df.loc[df["robust_z"].abs() > 2.5, ["week_start", "pct_yes", "trend",
                                          "remainder", "robust_z"]].round(2))

# ---------------------------------------------------------------------------
# 5. Figure: data + trend (top), remainder (bottom)
# ---------------------------------------------------------------------------
BLUE, ORANGE, INK, MUTED, GREY = "#257de0", "#f47230", "#191919", "#666666", "#9c9c9c"
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.6), dpi=200, sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1]})
d = df["week_start"]
a1.scatter(d, df["pct_yes"], s=16, color=GREY, zorder=2, label="Weekly % Yes")
a1.plot(d, df["trend"], color=BLUE, lw=2, zorder=3,
        label=f"Trend (robust LOESS, ~{int(best['span_weeks'])}-week span)")
a1.plot(d, df["trend_ma13"], color=ORANGE, lw=1.5, ls="--", zorder=3,
        label="13-week moving average")
a1.set_ylim(10, 40); a1.set_ylabel("% Yes", fontsize=8, color=INK)
a1.set_title("Q11 donated to a registered charity: trend + remainder",
             fontsize=10, color=INK, loc="left")
a1.legend(fontsize=7, frameon=False, loc="upper right", ncol=3)

sd = rem.std()
a2.axhspan(-2 * sd, 2 * sd, color="#e8f1fc", zorder=0, label="±2 SD")
a2.axhline(0, color=MUTED, lw=1)
a2.vlines(d, 0, rem, color=BLUE, lw=2, zorder=2)
flag = df["robust_z"].abs() > 2.5
a2.scatter(d[flag], rem[flag], s=30, color=ORANGE, zorder=3)
for dd, rr in zip(d[flag], rem[flag]):
    a2.annotate(f"{dd:%b %d}", (dd, rr), textcoords="offset points",
                xytext=(6, 0), va="center", fontsize=7, color=INK)
a2.set_ylabel("Remainder (pts)", fontsize=8, color=INK)
a2.xaxis.set_major_locator(mdates.MonthLocator())
a2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
for ax in (a1, a2):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", zorder=0)
    ax.tick_params(colors=MUTED, labelsize=7)
fig.tight_layout()
fig.savefig("fig_q11_trend_remainder.png")

# ---------------------------------------------------------------------------
# 6. Save
# ---------------------------------------------------------------------------
out = df[["week_start", "survey_week", "pct_yes", "trend", "remainder",
          "robust_z", "trend_ma13"]].copy()
out["week_start"] = out["week_start"].dt.date
out.round(3).to_csv("q11_trend_remainder.csv", index=False)
cv.round(4).to_csv("step10_span_cv.csv", index=False)
print("Saved q11_trend_remainder.csv, step10_span_cv.csv, fig_q11_trend_remainder.png")
