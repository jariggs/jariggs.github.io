"""
Step 17 - Plot model E's fitted values as a line over the raw daily data.

Input : data/daily_series_model.csv, data/count_model_design.csv (Step 12),
        data/model_E_coefficients.csv (Step 16)
Output: data/model_E_fitted.csv   (observed, fitted mean, 95% interval)
        fig24_model_E_fit.png

Fitted values are rebuilt from the saved coefficients (no refit):
    mu_t = exp(X_t . beta)
The 95% prediction interval for each day is the 2.5th-97.5th percentile
of the negative binomial distribution with mean mu_t and dispersion alpha.
"""

import numpy as np
import pandas as pd
from patsy import dmatrix
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BLUE, ORANGE, GREY, DARK = "#2a6fdb", "#c2410c", "#6b7280", "#123a7a"

# ---------------------------------------------------------------------------
# 1. Rebuild model E's design matrix and fitted values
# ---------------------------------------------------------------------------
y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D")
X = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                index_col="date").reindex(y.index)
coef = pd.read_csv("data/model_E_coefficients.csv", index_col="term")

t = np.arange(len(y))
B = dmatrix("bs(t, df=30, degree=3, include_intercept=False) - 1",
            {"t": t}, return_type="dataframe")          # same spline as Step 14
B.index = y.index
B.columns = [f"level spline {i + 1}" for i in range(30)]
XE = pd.concat([X, B], axis=1)

beta = coef.loc[XE.columns, "coefficient"].values
mu = pd.Series(np.exp(XE.values @ beta), index=y.index)
alpha = coef.loc["alpha", "coefficient"]
r = 1 / alpha
lo = stats.nbinom.ppf(0.025, r, r / (r + mu))
hi = stats.nbinom.ppf(0.975, r, r / (r + mu))
fitted = pd.DataFrame({"observed": y, "fitted": mu, "pi95_low": lo, "pi95_high": hi})
fitted.to_csv("data/model_E_fitted.csv", float_format="%.3f")
inside = ((y >= lo) & (y <= hi)).mean()
print(f"Fitted mean: {mu.mean():.2f} vs observed {y.mean():.2f}; "
      f"days inside 95% interval: {inside:.1%}")

# ---------------------------------------------------------------------------
# 2. Figure 24
#    (a) Full period: raw daily counts (dots) and model E's fitted line
#        (7-day average, so the weekly swing does not hide the data).
#    (b) One year close-up (2024): raw counts, fitted line, 95% interval.
#    (c) Monthly mean per day: observed vs model E.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(3, 1, figsize=(14, 14),
                       gridspec_kw={"height_ratios": [1.3, 1.1, 1]})

a = ax[0]
# Drawn daily, the fitted line swings every week (weekday effect) and turns
# into a solid band over 26 years, hiding the data. Here it is shown as a
# centred 7-day average; panel (b) shows the daily line.
mu7 = mu.rolling(7, center=True, min_periods=4).mean()
a.plot(mu7.index, mu7, color=DARK, linewidth=1.3, label="Model E fitted (7-day average)",
       zorder=2)
a.scatter(y.index, y, s=4, color=GREY, alpha=0.5, linewidths=0, label="Observed (daily)",
          zorder=3)
a.set_ylim(0, 45)
a.set_ylabel("Incidents per day")
a.set_title("(a) Raw daily counts and model E, January 2000 - August 2026 "
            "(y-axis capped at 45; 4 days above)", loc="left", fontsize=11)
a.xaxis.set_major_locator(mdates.YearLocator(2))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.set_xlim(y.index.min(), y.index.max())
a.legend(frameon=False, loc="upper right", markerscale=4)
ax[0].set_title("(a) Raw daily counts and model E (7-day average of fitted values), "
                "Jan 2000 - Aug 2026; y-axis capped at 45 (4 days above)", loc="left", fontsize=11)

a = ax[1]
win = slice("2024-01-01", "2024-12-31")
a.fill_between(mu[win].index, lo[y.index.slice_indexer("2024-01-01", "2024-12-31")],
               hi[y.index.slice_indexer("2024-01-01", "2024-12-31")],
               color="#dbe7fb", step="mid", label="95% prediction interval")
a.plot(mu[win].index, mu[win], color=DARK, linewidth=1.4, label="Model E fitted")
out = fitted[win][(fitted[win]["observed"] < fitted[win]["pi95_low"]) |
                  (fitted[win]["observed"] > fitted[win]["pi95_high"])]
a.scatter(y[win].index, y[win], s=10, color=GREY, zorder=3, label="Observed")
a.scatter(out.index, out["observed"], s=22, color=ORANGE, zorder=4,
          label="Outside 95% interval")
for d, lab in [("2024-07-04", "4 Jul"), ("2024-09-02", "Labor Day"),
               ("2024-11-28", "Thanksgiving"), ("2024-12-25", "25 Dec")]:
    a.annotate(lab, (pd.Timestamp(d), mu[d]), xytext=(0, 26 if mu[d] > 14 else -26),
               textcoords="offset points", ha="center", fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color="#9ca3af", linewidth=0.8))
a.set_ylim(0, None)
a.set_ylabel("Incidents per day")
a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
a.set_title("(b) Close-up, 2024: weekly cycle and holidays", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9, ncol=4, loc="upper left")

a = ax[2]
om, fm = y.resample("MS").mean(), mu.resample("MS").mean()
a.plot(om.index, om, color=GREY, linewidth=1.2, label="Observed (monthly mean)")
a.plot(fm.index, fm, color=DARK, linewidth=1.8, label="Model E (monthly mean)")
a.set_ylim(0, None)
a.set_ylabel("Mean incidents per day")
a.xaxis.set_major_locator(mdates.YearLocator(2))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.set_xlim(y.index.min(), y.index.max())
a.set_title("(c) Monthly mean incidents per day: observed vs model E", loc="left", fontsize=11)
a.legend(frameon=False, loc="upper right")

for a in ax:
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.spines[["top", "right"]].set_visible(False)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig24_model_E_fit.png", dpi=150)
print("Saved fig24_model_E_fit.png")
