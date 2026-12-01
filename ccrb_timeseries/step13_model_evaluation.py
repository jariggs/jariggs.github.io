"""
Step 13 - Evaluate the count models: point accuracy, prediction
intervals and residual diagnostics.

Input : data/daily_series_model.csv  (Step 8)
        data/count_model_design.csv  (Step 12 predictor table)
Output: data/model_accuracy.csv, data/interval_coverage.csv,
        data/residual_diagnostics.csv, data/cv_predictions.csv
        fig19_accuracy_intervals.png
        fig20_residual_diagnostics.png

1. POINT ACCURACY  (all in incidents per day)
   MAE   mean absolute error              - typical miss
   RMSE  root mean squared error          - penalises big misses
   MAPE  mean absolute percentage error   - undefined when a day has 0
         incidents (1 day here), and inflated by low-count days, so
         it is computed without zero days, and WAPE is added:
   WAPE  sum |error| / sum observed       - a stable percentage error
   Measured two ways:
   - In-sample: the model fitted to all days.
   - Out-of-sample: blocked cross-validation. Each calendar quarter is
     held out in turn; the model is refitted on all other days EXCEPT a
     7-day buffer either side of the quarter (so carry-over between days
     cannot leak), then predicts the held-out quarter. Note: the level
     segments were found from all data in Step 7, so the test still
     knows where the level changes - it measures how well the weekday,
     yearly, holiday and event terms generalise, not forecasting skill.
   Context:
   - Seasonal naive: each day predicted by the same weekday one week
     earlier (a standard benchmark).
   - Noise floor: the MAE/RMSE that would remain even if the model's
     expected counts were exactly right, because counts are random.
     Estimated by simulating counts from the fitted NB distribution.

2. PREDICTION INTERVALS
   80% and 95% intervals from each model's predictive distribution
   (Poisson or negative binomial with the fitted mean). Coverage = share
   of days whose observed count falls inside. A well-calibrated 95%
   interval contains about 95% of days. Checked overall, by period, by
   weekday and out-of-sample.

3. RESIDUAL DIAGNOSTICS
   Pearson residuals (y - mu) / sqrt(variance): mean 0, variance 1 if
   the model is right. Randomised quantile residuals: standard normal if
   the predictive distribution is right (checked with a Q-Q plot).
   Autocorrelation: ACF and PACF of the residuals, and Ljung-Box tests at
   lags 7, 14, 28 (null hypothesis: no autocorrelation left).
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")          # convergence chatter in CV refits
BLUE, ORANGE, GREY, DARK = "#2a6fdb", "#c2410c", "#6b7280", "#123a7a"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
rng = np.random.default_rng(42)

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D")
X = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                index_col="date").reindex(y.index)

def fit(model, yy, XX, start=None):
    if model == "poisson":
        return sm.Poisson(yy, XX).fit(disp=0, maxiter=200, start_params=start)
    return sm.NegativeBinomial(yy, XX, loglike_method="nb2").fit(
        disp=0, maxiter=500, start_params=start)

# ---------------------------------------------------------------------------
# 2. In-sample fits
# ---------------------------------------------------------------------------
res = {"poisson": fit("poisson", y, X), "negbin": fit("negbin", y, X)}
mu = {m: pd.Series(r.predict(), index=y.index) for m, r in res.items()}
alpha = res["negbin"].params["alpha"]

# ---------------------------------------------------------------------------
# 3. Out-of-sample: blocked cross-validation by quarter
# ---------------------------------------------------------------------------
BUFFER = pd.Timedelta(days=7)
quarters = y.index.to_period("Q")
cv = {m: pd.Series(np.nan, index=y.index) for m in res}
cv_alpha = pd.Series(np.nan, index=y.index)
for q in quarters.unique():
    test = quarters == q
    t0, t1 = y.index[test].min(), y.index[test].max()
    train = ~((y.index >= t0 - BUFFER) & (y.index <= t1 + BUFFER))
    Xtr = X[train]
    keep = Xtr.columns[(Xtr != 0).any()]          # drop columns absent from training
    for m in res:                                 # (e.g. an event inside the test quarter)
        start = res[m].params.reindex(list(keep) + (["alpha"] if m == "negbin" else []))
        r = fit(m, y[train], Xtr[keep], start=start.values)
        cv[m][test] = r.predict(X.loc[test, keep])
        if m == "negbin":
            cv_alpha[test] = r.params["alpha"]
print(f"Cross-validation: {quarters.nunique()} quarterly folds")

# ---------------------------------------------------------------------------
# 4. Point accuracy
# ---------------------------------------------------------------------------
def accuracy(obs, pred):
    e = obs - pred
    nz = obs > 0
    return {"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "MAPE_%": (e[nz].abs() / obs[nz]).mean() * 100,
            "WAPE_%": e.abs().sum() / obs.sum() * 100,
            "Bias (mean error)": e.mean()}

snaive = y.shift(7)                               # same weekday last week
ok = snaive.notna()
# noise floor: simulate counts from the fitted NB, compare with its own mean
r_nb = 1 / alpha
sims = stats.nbinom.rvs(r_nb, r_nb / (r_nb + mu["negbin"].values[None, :]),
                        size=(200, len(y)), random_state=rng)
floor_mae = np.abs(sims - mu["negbin"].values).mean()
floor_rmse = np.sqrt(((sims - mu["negbin"].values) ** 2).mean())
floor_wape = np.abs(sims - mu["negbin"].values).sum(axis=1).mean() / sims.sum(axis=1).mean() * 100

acc = pd.DataFrame({
    "Negative binomial - in-sample": accuracy(y, mu["negbin"]),
    "Negative binomial - out-of-sample": accuracy(y, cv["negbin"]),
    "Poisson - in-sample": accuracy(y, mu["poisson"]),
    "Poisson - out-of-sample": accuracy(y, cv["poisson"]),
    "Seasonal naive (same weekday last week)": accuracy(y[ok], snaive[ok]),
}).T
acc.loc["Noise floor (perfect expected counts)"] = [floor_mae, floor_rmse, np.nan,
                                                    floor_wape, 0.0]
# Accuracy for weekly and monthly totals (errors partly cancel when summed)
for lab, rule in [("weekly totals", "W"), ("monthly totals", "MS")]:
    o = y.resample(rule).sum()
    p_ = cv["negbin"].resample(rule).sum()
    acc.loc[f"Negative binomial - out-of-sample, {lab}"] = accuracy(o, p_)
acc.to_csv("data/model_accuracy.csv", float_format="%.3f")
print("\nPoint accuracy (incidents per day unless stated):")
print(acc.round(2).to_string())

# ---------------------------------------------------------------------------
# 5. Prediction intervals and coverage
# ---------------------------------------------------------------------------
def interval(model, m, level, a=alpha):
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    if model == "poisson":
        return stats.poisson.ppf(lo_q, m), stats.poisson.ppf(hi_q, m)
    r = 1 / a
    return (stats.nbinom.ppf(lo_q, r, r / (r + m)), stats.nbinom.ppf(hi_q, r, r / (r + m)))

rows, bands = [], {}
for model in ["poisson", "negbin"]:
    for level in (0.80, 0.95):
        for sample, m, a in [("in-sample", mu[model], alpha),
                             ("out-of-sample", cv[model], cv_alpha)]:
            lo, hi = interval(model, m.values, level,
                              a if np.isscalar(a) else a.values)
            inside = (y.values >= lo) & (y.values <= hi)
            rows.append({"model": model, "level": level, "sample": sample,
                         "coverage": inside.mean(), "mean_width": np.mean(hi - lo),
                         "below": (y.values < lo).mean(), "above": (y.values > hi).mean()})
            if sample == "out-of-sample":
                bands[(model, level)] = (lo, hi, inside)
cov = pd.DataFrame(rows)
cov.to_csv("data/interval_coverage.csv", index=False, float_format="%.4f")
print("\nPrediction-interval coverage:")
print(cov.round(3).to_string(index=False))

# NB 95% out-of-sample coverage by period and by weekday
lo95, hi95, in95 = bands[("negbin", 0.95)]
in95 = pd.Series(in95, index=y.index)
cov_year = in95.groupby(y.index.year).mean()
cov_dow = in95.groupby(y.index.dayofweek).mean().set_axis(DAYS)
print("\nNB 95% out-of-sample coverage by weekday:", cov_dow.round(3).to_dict())
print(f"by year: min {cov_year.min():.3f} ({cov_year.idxmin()}), "
      f"max {cov_year.max():.3f} ({cov_year.idxmax()})")

pd.DataFrame({"observed": y, "nb_in_sample": mu["negbin"], "nb_cv": cv["negbin"],
              "nb_cv_95_low": lo95, "nb_cv_95_high": hi95,
              "poisson_cv": cv["poisson"]}).to_csv("data/cv_predictions.csv",
                                                   float_format="%.3f")

# ---------------------------------------------------------------------------
# 6. Residual diagnostics (negative binomial, in-sample)
# ---------------------------------------------------------------------------
m_nb = mu["negbin"]
pearson = (y - m_nb) / np.sqrt(m_nb + alpha * m_nb ** 2)
pnb = r_nb / (r_nb + m_nb.values)
u = stats.nbinom.cdf(y - 1, r_nb, pnb) + rng.uniform(size=len(y)) * (
    stats.nbinom.pmf(y, r_nb, pnb))
quantile_resid = pd.Series(stats.norm.ppf(np.clip(u, 1e-10, 1 - 1e-10)), index=y.index)

r_acf = acf(pearson, nlags=60, fft=True)
r_pacf = pacf(pearson, nlags=60, method="ywm")
lb = acorr_ljungbox(pearson, lags=[7, 14, 28], return_df=True)
lb_p = acorr_ljungbox(res and (y - mu["poisson"]) / np.sqrt(mu["poisson"]),
                      lags=[7, 14, 28], return_df=True)

# Where does the autocorrelation come from? Smooth the residuals over 30
# and 90 days: if a slow-moving component remains, the level drifts
# within the Step 7 segments.
slow30 = pearson.rolling(30, center=True).mean()
share_slow = slow30.var() / pearson.var()
# ACF after removing that 30-day drift: what is left is short-run
fast = (pearson - pearson.rolling(91, center=True).mean()).dropna()
fast_acf = acf(fast, nlags=14, fft=True)
lb_fast = acorr_ljungbox(fast, lags=[7, 14, 28], return_df=True)

diag = pd.DataFrame({
    "value": [pearson.mean(), pearson.var(), stats.skew(quantile_resid),
              stats.kurtosis(quantile_resid), r_acf[1], r_acf[2], r_acf[7],
              r_acf[14], r_acf[28], share_slow, fast_acf[1], fast_acf[7]],
}, index=["Pearson residual mean (0 = unbiased)", "Pearson residual variance (1 = right)",
          "Quantile residual skewness (0 = normal)", "Quantile residual excess kurtosis (0 = normal)",
          "Residual ACF lag 1", "Residual ACF lag 2", "Residual ACF lag 7",
          "Residual ACF lag 14", "Residual ACF lag 28",
          "Share of residual variance in 30-day drift",
          "ACF lag 1 after removing 91-day drift", "ACF lag 7 after removing 91-day drift"])
for lag in (7, 14, 28):
    diag.loc[f"Ljung-Box lag {lag}: statistic (NB)"] = lb.loc[lag, "lb_stat"]
    diag.loc[f"Ljung-Box lag {lag}: p-value (NB)"] = lb.loc[lag, "lb_pvalue"]
    diag.loc[f"Ljung-Box lag {lag}: statistic after removing drift"] = lb_fast.loc[lag, "lb_stat"]
diag.to_csv("data/residual_diagnostics.csv", float_format="%.5g")
print("\nResidual diagnostics (negative binomial):")
print(diag.to_string(float_format=lambda v: f"{v:.4g}"))
print("Poisson Ljung-Box lag 7 statistic:", round(lb_p.loc[7, "lb_stat"], 1))

monthly_resid = pearson.resample("MS").mean()
print("\nMonthly mean Pearson residual: sd "
      f"{monthly_resid.std():.3f} (pure noise would give about "
      f"{1 / np.sqrt(30.4):.3f})")

# ---------------------------------------------------------------------------
# 7. Figure 19 - accuracy and prediction intervals
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 11))
gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])

a = fig.add_subplot(gs[0, :])                  # one year of out-of-sample bands
win = slice("2024-01-01", "2024-12-31")
lo80, hi80, _ = bands[("negbin", 0.80)]
band = pd.DataFrame({"lo95": lo95, "hi95": hi95, "lo80": lo80, "hi80": hi80},
                    index=y.index)[win]
a.fill_between(band.index, band["lo95"], band["hi95"], color="#dbe7fb", step="mid",
               label="95% interval")
a.fill_between(band.index, band["lo80"], band["hi80"], color="#9dbbf0", step="mid",
               label="80% interval")
a.plot(cv["negbin"][win].index, cv["negbin"][win], color=DARK, linewidth=1,
       label="Predicted (out-of-sample)")
outside = (y[win] < band["lo95"]) | (y[win] > band["hi95"])
a.scatter(y[win].index, y[win], s=8, color=GREY, zorder=3, label="Observed")
a.scatter(y[win][outside].index, y[win][outside], s=20, color=ORANGE, zorder=4,
          label="Outside 95% interval")
a.set_ylabel("Incidents per day")
a.set_ylim(0, None)
a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
a.set_title("(a) Negative binomial, out-of-sample predictions and intervals, 2024",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, ncol=5, loc="upper left")

a = fig.add_subplot(gs[1, 0])                  # coverage, both models
c = cov[cov["sample"] == "out-of-sample"]
xs = np.arange(2)
for i, (model, col) in enumerate([("poisson", ORANGE), ("negbin", DARK)]):
    vals = c[c["model"] == model].sort_values("level")["coverage"].values * 100
    bars = a.bar(xs + (i - 0.5) * 0.36, vals, width=0.32, color=col,
                 label="Poisson" if model == "poisson" else "Negative binomial")
    for xb, v in zip(xs + (i - 0.5) * 0.36, vals):
        a.text(xb, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9)
for xb, target in zip(xs, (80, 95)):
    a.hlines(target, xb - 0.4, xb + 0.4, color="#111827", linestyle="--", linewidth=1.2)
a.set_xticks(xs, ["80% interval", "95% interval"])
a.set_ylim(60, 100)
a.set_ylabel("Share of days inside the interval (%)")
a.set_title("(b) Out-of-sample coverage (dashed = target)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="upper left")

a = fig.add_subplot(gs[1, 1])                  # coverage by year
a.plot(cov_year.index, cov_year.values * 100, color=DARK, marker="o", markersize=4)
a.axhline(95, color="#111827", linestyle="--", linewidth=1)
a.set_ylabel("NB 95% coverage (%)")
a.set_ylim(80, 100)
a.set_title("(c) Negative binomial 95% coverage by year (out-of-sample)",
            loc="left", fontsize=11)
for ax in fig.axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig19_accuracy_intervals.png", dpi=150)

# ---------------------------------------------------------------------------
# 8. Figure 20 - residual diagnostics
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(3, 2, figsize=(14, 13))
n = len(pearson)
band95 = 1.96 / np.sqrt(n)

a = ax[0, 0]
a.scatter(pearson.index, pearson, s=2, color=GREY, alpha=0.4, linewidths=0)
a.plot(monthly_resid.index, monthly_resid, color=ORANGE, linewidth=1.5,
       label="Monthly mean residual")
a.axhline(0, color="#111827", linewidth=0.8)
a.set_ylim(-4, 6)
a.set_ylabel("Pearson residual")
a.set_title("(a) Residuals over time (clipped at -4 and +6)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)
a.xaxis.set_major_locator(mdates.YearLocator(4))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

a = ax[0, 1]
a.scatter(m_nb, pearson, s=2, color=GREY, alpha=0.3, linewidths=0)
bins = pd.qcut(m_nb, 20)
a.plot(m_nb.groupby(bins, observed=True).mean(), pearson.groupby(bins, observed=True).mean(),
       color=DARK, marker="o", linewidth=1.5, label="Mean residual (20 groups)")
a.axhline(0, color="#111827", linewidth=0.8)
a.set_ylim(-4, 6)
a.set_xlabel("Fitted mean (incidents/day)")
a.set_ylabel("Pearson residual")
a.set_xlim(5, 30)          # the few event days fitted above 30 are not shown
a.set_title("(b) Residuals vs fitted values (event days above 30 not shown)",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

for a, vals, title in [(ax[1, 0], r_acf, "(c) ACF of residuals"),
                       (ax[1, 1], r_pacf, "(d) PACF of residuals")]:
    lags = np.arange(1, len(vals))
    a.vlines(lags, 0, vals[1:], color=BLUE, linewidth=1.5)
    a.axhspan(-band95, band95, color="#e5e7eb")
    a.axhline(0, color="#111827", linewidth=0.8)
    for k in range(7, 61, 7):
        a.axvline(k, color=ORANGE, linestyle=":", linewidth=0.7)
    a.set_xlabel("Lag (days)")
    a.set_title(title + " (grey band = 95% limit for none)", loc="left", fontsize=11)

a = ax[2, 0]
lags = np.arange(1, len(fast_acf))
a.vlines(lags - 0.15, 0, r_acf[1:15], color=GREY, linewidth=3, label="Residuals as fitted")
a.vlines(lags + 0.15, 0, fast_acf[1:], color=BLUE, linewidth=3,
         label="After removing 91-day drift")
a.axhspan(-band95, band95, color="#e5e7eb")
a.axhline(0, color="#111827", linewidth=0.8)
a.set_xlabel("Lag (days)")
a.set_ylabel("Autocorrelation")
a.set_title("(e) Where the autocorrelation comes from", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

a = ax[2, 1]
osm, osr = stats.probplot(quantile_resid, dist="norm", fit=False)
a.scatter(osm, osr, s=3, color=GREY)
a.plot([-4, 4], [-4, 4], color=DARK, linewidth=1.5)
a.set_xlim(-4.2, 4.2); a.set_ylim(-4.5, 6)
a.set_xlabel("Normal quantiles")
a.set_ylabel("Randomised quantile residuals")
a.set_title("(f) Q-Q plot: on the line = distribution is right", loc="left", fontsize=11)

for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig20_residual_diagnostics.png", dpi=150)
print("\nSaved fig19_accuracy_intervals.png and fig20_residual_diagnostics.png")
plt.show()
