"""
Step 14 - Replace the level segments with a flexible spline, and compare.

Input : data/daily_series_model.csv  (Step 8)
        data/count_model_design.csv  (Step 12 predictor table)
Output: data/level_model_comparison.csv
        data/level_model_effects.csv
        data/level_model_cv_predictions.csv
        fig21_level_comparison.png
        fig22_level_residuals_effects.png

Step 13 found autocorrelation left in the negative binomial residuals,
mostly slow drift of the level inside the fixed Step 7 segments. Here the
level term is replaced by a cubic B-spline of time (a smooth curve built
from overlapping pieces joined at "knots"). More knots = more flexible.

Candidate level terms (all other terms identical to Step 12):
  A. Segments                - Step 12 (10 fixed levels)
  B. Spline, knot every 24 months
  C. Spline, knot every 12 months
  D. Spline, knot every 6 months
  E. Segments + 12-month spline: the steps keep the abrupt shifts, the
     spline follows the drift between them.
Knots closer than about 6 months were also tried in exploration: the
spline then starts to reproduce the yearly cycle itself and the yearly
Fourier estimates become unstable (4-month knots more than tripled the
first Fourier coefficient), so they are not used.

Comparison: AIC/BIC, overdispersion (alpha), out-of-sample accuracy and
interval coverage (blocked quarterly cross-validation, as in Step 13),
residual autocorrelation and Ljung-Box tests, month-to-month residual
drift, stability of the yearly cycle, and stability of the weekday and
holiday rate ratios.
"""

# ---------------------------------------------------------------------------
# 1. Imports, data and the candidate design matrices
# ---------------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")
BLUE, ORANGE, GREY, DARK, LIGHT = "#2a6fdb", "#c2410c", "#6b7280", "#123a7a", "#93b4ef"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D")
X12 = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                  index_col="date").reindex(y.index)
level_cols = [c for c in X12.columns if c.startswith("level:")]
base = X12.drop(columns=level_cols)          # constant, weekday, yearly, holidays, events
t = np.arange(len(y))                        # days since 1 Jan 2000

def spline_basis(months):
    """Cubic B-spline of time with about one interior knot every `months`."""
    df = int(round(len(y) / 30.44 / months)) + 3     # +3: cubic pieces
    B = dmatrix(f"bs(t, df={df}, degree=3, include_intercept=False) - 1",
                {"t": t}, return_type="dataframe")
    B.index = y.index
    B.columns = [f"level spline {i + 1}" for i in range(B.shape[1])]
    return B

candidates = {
    "A. Segments (Step 12)": X12,
    "B. Spline, 24-month knots": pd.concat([base, spline_basis(24)], axis=1),
    "C. Spline, 12-month knots": pd.concat([base, spline_basis(12)], axis=1),
    "D. Spline, 6-month knots": pd.concat([base, spline_basis(6)], axis=1),
    "E. Segments + 12-month spline": pd.concat([base, X12[level_cols],
                                                spline_basis(12)], axis=1),
}

def fit_nb(yy, XX, start=None):
    return sm.NegativeBinomial(yy, XX, loglike_method="nb2").fit(
        disp=0, maxiter=1000, start_params=start)

# ---------------------------------------------------------------------------
# 2. Fit each candidate to all days
# ---------------------------------------------------------------------------
fits = {name: fit_nb(y, XX) for name, XX in candidates.items()}
mus = {name: pd.Series(r.predict(), index=y.index) for name, r in fits.items()}
for name, r in fits.items():
    print(f"{name:32s} parameters {len(r.params):3d}  converged {r.mle_retvals['converged']}")

# ---------------------------------------------------------------------------
# 3. Blocked quarterly cross-validation (same design as Step 13)
# ---------------------------------------------------------------------------
BUFFER = pd.Timedelta(days=7)
quarters = y.index.to_period("Q")
cv_mu = {n: pd.Series(np.nan, index=y.index) for n in candidates}
cv_alpha = {n: pd.Series(np.nan, index=y.index) for n in candidates}
for q in quarters.unique():
    test = quarters == q
    t0, t1 = y.index[test].min(), y.index[test].max()
    train = ~((y.index >= t0 - BUFFER) & (y.index <= t1 + BUFFER))
    for name, XX in candidates.items():
        Xtr = XX[train]
        keep = Xtr.columns[(Xtr != 0).any()]
        start = fits[name].params.reindex(list(keep) + ["alpha"]).values
        r = fit_nb(y[train], Xtr[keep], start=start)
        cv_mu[name][test] = r.predict(XX.loc[test, keep])
        cv_alpha[name][test] = r.params["alpha"]
print(f"Cross-validation done: {quarters.nunique()} folds x {len(candidates)} models")

# ---------------------------------------------------------------------------
# 4. Comparison measures
# ---------------------------------------------------------------------------
def coverage(m, a, level):
    r = 1 / a
    p = r / (r + m)
    lo = stats.nbinom.ppf((1 - level) / 2, r, p)
    hi = stats.nbinom.ppf(1 - (1 - level) / 2, r, p)
    return ((y.values >= lo) & (y.values <= hi)).mean()

fcols = [c for c in base.columns if c.startswith("yearly")]
doy = pd.date_range("2001-01-01", "2001-12-31")
ang = 2 * np.pi * (doy.dayofyear - 1) / 365.25
F = np.column_stack([fn(k * ang) for k in range(1, 4) for fn in (np.sin, np.cos)])

rows, resid = [], {}
for name, r in fits.items():
    a = r.params["alpha"]
    m = mus[name]
    pr = (y - m) / np.sqrt(m + a * m ** 2)           # Pearson residuals
    resid[name] = pr
    ac = acf(pr, nlags=28, fft=True)
    lb = acorr_ljungbox(pr, lags=[7, 28], return_df=True)["lb_stat"]
    e = y - cv_mu[name]
    yearly = np.exp(F @ r.params[fcols].values)
    rows.append({
        "model": name, "parameters": len(r.params), "AIC": r.aic, "BIC": r.bic,
        "alpha": a,
        "CV MAE": e.abs().mean(), "CV RMSE": np.sqrt((e ** 2).mean()),
        "CV 80% coverage": coverage(cv_mu[name].values, cv_alpha[name].values, 0.80),
        "CV 95% coverage": coverage(cv_mu[name].values, cv_alpha[name].values, 0.95),
        "Residual ACF lag 1": ac[1], "Residual ACF lag 7": ac[7],
        "Residual ACF lag 28": ac[28],
        "Ljung-Box lag 7": lb.loc[7], "Ljung-Box lag 28": lb.loc[28],
        "Monthly residual sd (noise about 0.18)": pr.resample("MS").mean().std(),
        "Yearly cycle low (rate ratio)": yearly.min(),
        "Yearly cycle high (rate ratio)": yearly.max(),
    })
cmp = pd.DataFrame(rows).set_index("model")
cmp.to_csv("data/level_model_comparison.csv", float_format="%.4f")
pd.set_option("display.width", 250)
print("\nComparison:")
print(cmp.T.to_string(float_format=lambda v: f"{v:,.3f}"))

pd.DataFrame({n: cv_mu[n] for n in candidates}).assign(observed=y).to_csv(
    "data/level_model_cv_predictions.csv", float_format="%.3f")

# ---------------------------------------------------------------------------
# 5. Effect stability: do the weekday and holiday rate ratios change?
#    Intervals use the larger of HAC (7-day) and model-based standard
#    errors, as in Step 12.
# ---------------------------------------------------------------------------
def effects(name):
    XX = candidates[name]
    r_m = fits[name]
    r_h = sm.NegativeBinomial(y, XX, loglike_method="nb2").fit(
        disp=0, maxiter=1000, start_params=r_m.params.values,
        cov_type="HAC", cov_kwds={"maxlags": 7})
    se = np.maximum(r_h.bse, r_m.bse)
    terms = [c for c in XX.columns if c.startswith(("weekday", "holiday", "around", "event"))]
    out = pd.DataFrame({"rate_ratio": np.exp(r_m.params[terms]),
                        "ci_low": np.exp(r_m.params[terms] - 1.96 * se[terms]),
                        "ci_high": np.exp(r_m.params[terms] + 1.96 * se[terms])})
    return out

eff_A = effects("A. Segments (Step 12)")
BEST = "E. Segments + 12-month spline"
eff_E = effects(BEST)
eff_C = effects("C. Spline, 12-month knots")
eff = pd.concat({"segments": eff_A, "spline_12m": eff_C, "segments_plus_spline": eff_E}, axis=1)
eff.columns = ["_".join(c) for c in eff.columns]
eff.to_csv("data/level_model_effects.csv", float_format="%.4f")
main = [c for c in eff.index if c.startswith(("holiday", "around", "weekday: "))]
diff = (np.log(eff.loc[main, "segments_plus_spline_rate_ratio"]) -
        np.log(eff.loc[main, "segments_rate_ratio"])).abs()
print(f"\nWeekday/holiday rate ratios, segments vs segments+spline: median change "
      f"{(np.exp(diff.median()) - 1) * 100:.1f}%, largest "
      f"{(np.exp(diff.max()) - 1) * 100:.1f}% ({diff.idxmax()})")
show = eff.loc[[c for c in eff.index if c.startswith(("holiday", "around", "event"))],
               ["segments_rate_ratio", "spline_12m_rate_ratio", "segments_plus_spline_rate_ratio"]]
print(show.round(3).to_string())

# ---------------------------------------------------------------------------
# 6. Figure 21 - the fitted level and overall comparison
#    Level curve = exp(constant + level terms): expected count on a
#    Monday that is not a holiday, at the yearly-cycle average.
# ---------------------------------------------------------------------------
def level_curve(name):
    XX, p = candidates[name], fits[name].params
    cols = ["const"] + [c for c in XX.columns if c.startswith(("level", "level spline"))]
    return pd.Series(np.exp(XX[cols].values @ p[cols].values), index=y.index)

# Monday-equivalent observed level: monthly mean of observed / (fitted / level)
fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(3, 2, height_ratios=[1.3, 1, 1])
a = fig.add_subplot(gs[0, :])
adj = y / (mus[BEST] / level_curve(BEST))          # observed, non-level effects removed
a.plot(adj.resample("MS").mean(), color="#d1d5db", linewidth=1.2,
       label="Observed, adjusted to a regular Monday (monthly mean)")
styles = {"A. Segments (Step 12)": (ORANGE, 2.2, "-"),
          "C. Spline, 12-month knots": (LIGHT, 2, "-"),
          "D. Spline, 6-month knots": (BLUE, 1.2, "--"),
          BEST: (DARK, 1.6, "-")}
for name, (col, lw, ls) in styles.items():
    lc = level_curve(name)
    a.plot(lc.index, lc.values, color=col, linewidth=lw, linestyle=ls, label=name[3:])
a.set_ylabel("Incidents per day (regular Monday)")
a.set_ylim(0, None)
a.xaxis.set_major_locator(mdates.YearLocator(2))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.set_title("(a) Fitted level under each level term", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")

names = list(candidates)
short = ["A Segments", "B Spline 24m", "C Spline 12m", "D Spline 6m", "E Seg + spline"]
cols_bar = [ORANGE, "#c7d7f5", LIGHT, BLUE, DARK]
panels = [("BIC", "(b) BIC (lower = better)", lambda v: v - cmp["BIC"].max()),
          ("Ljung-Box lag 7", "(c) Ljung-Box statistic, lag 7 (lower = less autocorrelation)", None),
          ("CV MAE", "(d) Out-of-sample MAE (incidents/day)", None),
          ("Monthly residual sd (noise about 0.18)", "(e) Month-to-month residual drift\n(dashed = pure noise)", None)]
for k, (col, title, tf) in enumerate(panels):
    a = fig.add_subplot(gs[1 + k // 2, k % 2])
    vals = cmp[col].values
    if col == "BIC":
        vals = vals - cmp.loc["A. Segments (Step 12)", "BIC"]
        title = "(b) BIC change vs segments (lower = better)"
    a.bar(short, vals, color=cols_bar)
    for xi, v in enumerate(vals):
        a.text(xi, v, f"{v:,.0f}" if abs(v) >= 10 else f"{v:.2f}", ha="center",
               va="bottom" if v >= 0 else "top", fontsize=9)
    if col == "CV MAE":
        a.set_ylim(3.2, vals.max() + 0.08)
        a.axhline(3.34, color="#111827", linestyle="--", linewidth=1)
        a.text(4.4, 3.345, "noise floor", fontsize=8, ha="right", va="bottom")
    if col.startswith("Monthly"):
        a.axhline(1 / np.sqrt(30.44), color="#111827", linestyle="--", linewidth=1)
        a.set_ylim(0, None)
    a.axhline(0, color="#111827", linewidth=0.8)
    a.set_title(title, loc="left", fontsize=11)
    a.tick_params(axis="x", labelsize=9)
for ax in fig.axes:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig21_level_comparison.png", dpi=150)

# ---------------------------------------------------------------------------
# 7. Figure 22 - residual autocorrelation and effect stability
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
a = ax[0]
lags = np.arange(1, 29)
for i, (name, col) in enumerate([("A. Segments (Step 12)", ORANGE),
                                 ("C. Spline, 12-month knots", LIGHT),
                                 (BEST, DARK)]):
    ac = acf(resid[name], nlags=28, fft=True)[1:]
    a.vlines(lags + (i - 1) * 0.25, 0, ac, color=col, linewidth=2.2, label=name[3:])
band = 1.96 / np.sqrt(len(y))
a.axhspan(-band, band, color="#e5e7eb")
a.axhline(0, color="#111827", linewidth=0.8)
a.set_xlabel("Lag (days)")
a.set_ylabel("Residual autocorrelation")
a.set_title("(a) Residual ACF (grey band = 95% limit for none)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

a = ax[1]
sel = [c for c in eff.index if c.startswith(("holiday", "around", "weekday"))]
xv, yv = eff.loc[sel, "segments_rate_ratio"], eff.loc[sel, "segments_plus_spline_rate_ratio"]
a.scatter(xv, yv, color=DARK, s=25)
lim = [0.4, 1.8]
a.plot(lim, lim, color="#111827", linewidth=0.8)
a.set_xscale("log"); a.set_yscale("log")
a.set_xlim(lim); a.set_ylim(lim)
ticks = [0.5, 0.75, 1, 1.25, 1.5]
a.set_xticks(ticks, [str(v) for v in ticks]); a.set_yticks(ticks, [str(v) for v in ticks])
a.xaxis.set_minor_formatter(plt.NullFormatter()); a.yaxis.set_minor_formatter(plt.NullFormatter())
for lab in ["holiday: Labor Day", "holiday: Christmas Day",
            "holiday: Thanksgiving Day"]:
    a.annotate(lab.split(": ")[1], (xv[lab], yv[lab]), xytext=(5, -10),
               textcoords="offset points", fontsize=8)
a.set_xlabel("Rate ratio, segments (Step 12)")
a.set_ylabel("Rate ratio, segments + 12-month spline")
a.set_title("(b) Weekday and holiday effects: on the line = unchanged",
            loc="left", fontsize=11)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig22_level_residuals_effects.png", dpi=150)
print("\nSaved fig21_level_comparison.png and fig22_level_residuals_effects.png")
plt.show()
