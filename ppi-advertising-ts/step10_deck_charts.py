"""
Step 10: Chart images for the presentation, sized for the slide template and drawn in
the template's colours (blue 0075BF, navy 203661, yellow FFCF05, grey 7B8490) and Arial.
Bar and line charts that PowerPoint can draw natively are built in the deck itself;
these images are for statistical graphics PowerPoint cannot draw (ACF, STL panels,
forecast fan chart).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, NAVY, YELLOW, GREY = "#0075BF", "#203661", "#FFCF05", "#7B8490"

y = (pd.read_csv("data/PCU541810541810.csv", parse_dates=["observation_date"],
                 index_col="observation_date")["PCU541810541810"].asfreq("MS"))
dy = y.diff().dropna()

# --- 1. History with the three unusual episodes (for a half-width slide column) ---
fig, ax = plt.subplots(figsize=(6.2, 4.4))
ax.plot(y.index, y, color=NAVY, lw=1.4)
for d0, d1, lab, yy in [("2000-09-01", "2000-11-01", "A", 121), ("2019-12-01", "2020-02-01", "B", 146),
                        ("2021-09-15", "2022-02-15", "C", 128)]:
    ax.axvspan(pd.Timestamp(d0), pd.Timestamp(d1), color=YELLOW, alpha=0.55, lw=0)
    mid = pd.Timestamp(d0) + (pd.Timestamp(d1) - pd.Timestamp(d0)) / 2
    ax.text(mid, yy, lab, ha="center", fontsize=13, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=BLUE))
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(axis="y", ls=":", color=GREY, alpha=0.6)
fig.tight_layout()
fig.savefig("figures/deck_episodes.png", dpi=220)

# --- 2. ACF of the level vs ACF of monthly changes -------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
n = len(y)
for ax, s, title in [(axes[0], y, "Index level: decays very slowly"),
                     (axes[1], dy, "Monthly change: essentially no autocorrelation")]:
    r = acf(s, nlags=36)
    lags = np.arange(len(r))
    ax.vlines(lags[1:], 0, r[1:], color=BLUE, lw=2)
    ax.plot(lags[1:], r[1:], "o", color=BLUE, ms=4)
    band = 1.96 / np.sqrt(len(s))
    ax.axhspan(-band, band, color=GREY, alpha=0.25, lw=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=12, color=NAVY)
    ax.set_xlabel("Lag (months)")
    ax.set_ylim(-0.3, 1.05)
axes[0].set_ylabel("Autocorrelation")
fig.tight_layout()
fig.savefig("figures/deck_acf.png", dpi=220)

# --- 3. Compact STL decomposition --------------------------------------------------
stl = STL(y, period=12, seasonal=13, robust=True).fit()
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
for ax, s, title, kind in [(axes[0], stl.trend, "Trend (range 100 to 155)", "line"),
                           (axes[1], stl.seasonal, "Seasonal (range under 1 point)", "line"),
                           (axes[2], stl.resid, "Remainder (shocks)", "dots")]:
    if kind == "line":
        ax.plot(s.index, s, color=NAVY if "Trend" in title else BLUE, lw=1.1)
    else:
        ax.scatter(s.index, s, s=5, color=BLUE)
        ax.axhline(0, color="black", lw=0.7)
    ax.set_title(title, fontsize=12, color=NAVY)
    ax.xaxis.set_major_locator(mdates.YearLocator(10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", ls=":", color=GREY, alpha=0.6)
axes[1].set_ylim(-8, 8)          # same scale feel: show how small seasonality is
axes[2].set_ylim(-8, 8)
fig.tight_layout()
fig.savefig("figures/deck_stl.png", dpi=220)

# --- 4. Final model: fitted line, forecast fan to Oct 2027 (as Step 8) -------------
ramp = pd.Series(0.0, index=y.index); ramp.loc["2021-11-01":"2022-02-01"] = [0.25, 0.5, 0.75, 1.0]
ramp.loc["2022-03-01":] = 1.0
dip = pd.Series(0.0, index=y.index); dip.loc["2021-10-01"] = 1.0
X = sm.add_constant(pd.DataFrame({"surge_ramp": ramp.diff(), "oct2021_dip": dip.diff()}).dropna())
fit = sm.OLS(dy, X).fit()
mu = fit.params["const"]
fitted = (y.shift(1) + fit.fittedvalues).dropna()
rng = np.random.default_rng(2027); B = 10000
future = pd.date_range("2026-11-01", "2027-10-01", freq="MS"); h = len(future)
pool = fit.resid.values[-36:] - fit.resid.values[-36:].mean()
mu_b = mu + rng.choice(fit.resid.values - fit.resid.values.mean(), size=(B, len(fit.resid))).mean(axis=1)
paths = y.iloc[-1] + np.cumsum(rng.choice(pool, size=(B, h)) + mu_b[:, None], axis=1)
lo95, lo80, hi80, hi95 = np.percentile(paths, [2.5, 10, 90, 97.5], axis=0)
point = y.iloc[-1] + mu * np.arange(1, h + 1)

fig, ax = plt.subplots(figsize=(8.2, 4.5))
s = "2019-01-01"
ax.scatter(y.loc[s:].index, y.loc[s:], s=14, color="black", zorder=3, label="Actual")
ax.plot(fitted.loc[s:].index, fitted.loc[s:], color=BLUE, lw=1.3, label="Model (fitted)")
ax.fill_between(future, lo95, hi95, color=BLUE, alpha=0.15, lw=0, label="95% range")
ax.fill_between(future, lo80, hi80, color=BLUE, alpha=0.35, lw=0, label="80% range")
ax.plot([y.index[-1], *future], [y.iloc[-1], *point], color=NAVY, lw=2.4, ls="--", label="Forecast")
ax.axvspan(pd.Timestamp("2021-09-15"), pd.Timestamp("2022-02-15"), color=YELLOW, alpha=0.45, lw=0)
ax.text(pd.Timestamp("2022-04-01"), 136.2, "2021-22 surge", ha="left", fontsize=10, color=NAVY)
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.xaxis.set_major_locator(mdates.YearLocator(1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(axis="y", ls=":", color=GREY, alpha=0.6)
ax.legend(frameon=False, fontsize=9.5, loc="upper left")
fig.tight_layout()
fig.savefig("figures/deck_forecast.png", dpi=220)
print(f"Oct 2027 {point[-1]:.2f} 80% {lo80[-1]:.2f}-{hi80[-1]:.2f} 95% {lo95[-1]:.2f}-{hi95[-1]:.2f}")
