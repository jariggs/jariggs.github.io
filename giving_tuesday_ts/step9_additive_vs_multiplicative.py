"""
Giving Tuesday Time Series Project -- Step 9
Additive or multiplicative decomposition? Diagnostics before decomposing the
weekly Q11 series into trend, seasonal and remainder components.

  Additive       : y = trend + seasonal + remainder
  Multiplicative : y = trend x seasonal x remainder  (= additive on log y)
Multiplicative is preferred when the size of the seasonal swings and of the
noise grows with the level of the series; additive when it does not.

Checks
  1. Spread vs level: does the variability of 4-week blocks rise with their mean?
  2. Box-Cox / Guerrero transformation parameter (lambda 1 = additive,
     lambda 0 = log, i.e. multiplicative).
  3. Fit both models with classical decomposition at the candidate periods
     (4 weeks ~ monthly cycle, 13 weeks ~ quarterly cycle) and compare:
     error, seasonal strength (and a permutation test of it), whether
     remainder size depends on the trend level, remainder autocorrelation.
  NOTE: an annual (52-week) seasonal component cannot be estimated: it needs
  at least two full years (104 weeks) and we have 45.

Input : q11_model_data_v2.csv
Output: step9_decomposition_check.csv, fig_q11_additive_vs_multiplicative.png
Packages: pandas, numpy, scipy, statsmodels, matplotlib
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import boxcox_normmax
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_csv("q11_model_data_v2.csv", parse_dates=["week_start"])
y = df.set_index("week_start")["pct_yes"].asfreq("W-MON")   # regular weekly index
assert y.notna().all() and len(y) == 45
OUTLIERS = ["2026-03-30", "2026-10-19"]   # the two outlier weeks from Step 2
PERIODS = [4, 13]
rng = np.random.default_rng(42)           # fixed seed -> replicable permutations

# ---------------------------------------------------------------------------
# 2. Spread vs level on non-overlapping 4-week blocks
#    Slope of log(SD) on log(mean): ~0 -> additive, ~1 -> multiplicative.
#    Repeated without the two outlier weeks, because a single spike raises
#    both a block's mean and its SD and can fake a relationship.
# ---------------------------------------------------------------------------
def spread_level(series, block=4):
    v = series.values
    k = len(v) // block
    b = v[-k * block:].reshape(k, block)          # drop the oldest leftovers
    mean, sd = b.mean(axis=1), b.std(axis=1, ddof=1)
    lr = stats.linregress(np.log(mean), np.log(sd))
    return mean, sd, lr

mean_all, sd_all, lr_all = spread_level(y)
y_no_out = y.drop(pd.to_datetime(OUTLIERS))
mean_no, sd_no, lr_no = spread_level(y_no_out)
print(f"Spread-level slope, all weeks      : {lr_all.slope:.2f} (p = {lr_all.pvalue:.3f})")
print(f"Spread-level slope, outliers removed: {lr_no.slope:.2f} (p = {lr_no.pvalue:.3f})")

# Benchmark: pure binomial sampling noise. SD of a proportion is
# sqrt(p(1-p)/n), so between 15% and 30% the SD rises by only ~28% while the
# level doubles: an elasticity of about 0.36 (closer to additive).
p_lo, p_hi = 0.15, 0.30
elast = np.log(np.sqrt(p_hi * (1 - p_hi)) / np.sqrt(p_lo * (1 - p_lo))) / np.log(p_hi / p_lo)
print(f"Binomial benchmark elasticity (15% -> 30%): {elast:.2f}")

# ---------------------------------------------------------------------------
# 3. Transformation parameter
#    Box-Cox (maximum likelihood) and Guerrero's method (lambda that makes
#    SD / mean^(1 - lambda) most constant across blocks), searched on [-1, 2].
# ---------------------------------------------------------------------------
lam_bc = boxcox_normmax(y.values, method="mle")
def guerrero(series, block):
    v = series.values
    k = len(v) // block
    b = v[-k * block:].reshape(k, block)
    mu, sd = b.mean(axis=1), b.std(axis=1, ddof=1)
    grid = np.linspace(-1, 2, 301)
    cv = [np.std(sd / mu ** (1 - l), ddof=1) / np.mean(sd / mu ** (1 - l)) for l in grid]
    return grid[int(np.argmin(cv))]
print(f"Box-Cox lambda (MLE): {lam_bc:.2f}")
for b in PERIODS:
    print(f"Guerrero lambda, block {b:2d}: all weeks {guerrero(y, b):.2f} | "
          f"outliers removed {guerrero(y_no_out.reset_index(drop=True), b):.2f}")

# ---------------------------------------------------------------------------
# 4. Fit both decompositions at each candidate period and compare
# ---------------------------------------------------------------------------
def seasonal_strength(series, period, model):
    """Hyndman's F_S = max(0, 1 - Var(R) / Var(S + R)); on the log scale for
    the multiplicative model, so the two are comparable."""
    r = seasonal_decompose(series, model=model, period=period)
    if model == "additive":
        s, e = r.seasonal, r.resid
    else:
        s, e = np.log(r.seasonal), np.log(r.resid)
    e = e.dropna()
    return max(0.0, 1 - np.var(e) / np.var((s + e).dropna()))

rows = []
for P in PERIODS:
    for model in ["additive", "multiplicative"]:
        r = seasonal_decompose(y, model=model, period=P)
        fitted = r.trend + r.seasonal if model == "additive" else r.trend * r.seasonal
        err = (y - fitted).dropna()                # error on the % scale for both
        fs = seasonal_strength(y, P, model)
        # Permutation test: is F_S larger than for randomly shuffled weeks?
        null = [seasonal_strength(pd.Series(rng.permutation(y.values), index=y.index), P, model)
                for _ in range(1000)]
        # Does remainder size grow with the trend level? (Spearman)
        tr = r.trend.dropna()
        rho = stats.spearmanr(tr, err.abs().reindex(tr.index))
        lb = acorr_ljungbox(err, lags=[8])["lb_pvalue"].iloc[0]
        s = r.seasonal.iloc[:P]
        amp = (s.max() - s.min()) if model == "additive" else (s.max() - s.min()) * tr.mean()
        rows.append({"period": P, "model": model, "sse": (err ** 2).sum(),
                     "rmse_pts": np.sqrt((err ** 2).mean()),
                     "seasonal_range_pts": amp, "seasonal_strength": fs,
                     "perm_p": np.mean(np.array(null) >= fs),
                     "resid_vs_level_rho": rho.statistic, "resid_vs_level_p": rho.pvalue,
                     "ljung_box_p_lag8": lb})
res = pd.DataFrame(rows).round(3)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
res.to_csv("step9_decomposition_check.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Figure: (a) spread vs level, (b) additive vs multiplicative fitted
#    values (trend + seasonal) at period 13, where they differ most
# ---------------------------------------------------------------------------
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=200,
                             gridspec_kw={"width_ratios": [1, 1.6]})
a1.scatter(mean_all, sd_all, s=40, color=BLUE, edgecolor="white", zorder=3,
           label="4-week blocks")
xx = np.linspace(mean_all.min(), mean_all.max(), 50)
a1.plot(xx, np.exp(lr_all.intercept) * xx ** lr_all.slope, color=MUTED, lw=1, ls="--")
a1.set_xlabel("Block mean (% Yes)", fontsize=8, color=INK)
a1.set_ylabel("Block standard deviation (pts)", fontsize=8, color=INK)
a1.set_title("(a) Spread vs level", fontsize=9, color=INK, loc="left")

r_add = seasonal_decompose(y, model="additive", period=13)
r_mul = seasonal_decompose(y, model="multiplicative", period=13)
a2.scatter(y.index, y, s=14, color="#bbbbbb", zorder=2, label="Weekly % Yes")
a2.plot(y.index, r_add.trend + r_add.seasonal, color=BLUE, lw=2, label="Additive fit")
a2.plot(y.index, r_mul.trend * r_mul.seasonal, color=ORANGE, lw=2, ls="--",
        label="Multiplicative fit")
a2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
a2.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
a2.set_ylabel("% Yes", fontsize=8, color=INK)
a2.set_title("(b) Trend + seasonal, period 13 weeks", fontsize=9, color=INK, loc="left")
a2.legend(fontsize=7, frameon=False, loc="upper right")
for ax in (a1, a2):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", zorder=0)
    ax.tick_params(colors=MUTED, labelsize=7)
fig.tight_layout()
fig.savefig("fig_q11_additive_vs_multiplicative.png")
print("Saved step9_decomposition_check.csv and fig_q11_additive_vs_multiplicative.png")
