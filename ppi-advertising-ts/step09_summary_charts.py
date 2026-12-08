"""
Step 9: Charts for the executive summary.

Chart 1: history and forecast to Oct 2027 (final model)
Chart 2: forecast accuracy of every candidate model from Steps 5-7 on ONE common
         rolling-origin window (forecast origins Jan 2024 - Sep 2026), so they can be
         compared fairly. Steps 5-7 used different windows, so their tables are not
         directly comparable with each other.
Chart 3: prediction-interval calibration, Step 6 approach vs final model
         (coverage figures from Step 7, same window)
"""

# --- 1. Import libraries ------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

warnings.filterwarnings("ignore")
pd.set_option("display.width", 150)
BLUE, GREY, ORANGE = "#2a6f97", "#9a9a9a", "#e76f51"

# --- 2. Load the data ---------------------------------------------------------
y = (pd.read_csv("data/PCU541810541810.csv", parse_dates=["observation_date"],
                 index_col="observation_date")["PCU541810541810"].asfreq("MS"))
dy = y.diff().dropna()

# Intervention terms for the final model (same definition as Steps 7-8)
ramp = pd.Series(0.0, index=y.index)
ramp.loc["2021-11-01":"2022-02-01"] = [0.25, 0.50, 0.75, 1.00]
ramp.loc["2022-03-01":] = 1.0
dip = pd.Series(0.0, index=y.index)
dip.loc["2021-10-01"] = 1.0
X_int = sm.add_constant(pd.DataFrame({"surge_ramp": ramp.diff(), "oct2021_dip": dip.diff()}).dropna())

# --- 3. Candidate models: each returns forecasts for horizons 1..h -----------
def rw_drift(x, h):
    return ARIMA(x, order=(0, 1, 0), trend="t").fit().forecast(h).values

def seasonal_plus_drift(x, h, method):
    seas = (STL(x, period=12, seasonal=13, robust=True).fit().seasonal if method == "stl"
            else seasonal_decompose(x, model="additive", period=12).seasonal)
    return rw_drift(x - seas, h) + np.resize(seas.iloc[-12:].values, h)

models = {
    "STL + drift":                 lambda x, h: seasonal_plus_drift(x, h, "stl"),
    "Classical + drift":           lambda x, h: seasonal_plus_drift(x, h, "classical"),
    "Seasonal ETS(A,Ad,A)":        lambda x, h: ETSModel(x, error="add", trend="add", damped_trend=True,
                                                         seasonal="add", seasonal_periods=12)
                                                .fit(disp=False, maxiter=2000).forecast(h).values,
    "Damped trend ETS(A,Ad,N)":    lambda x, h: ETSModel(x, error="add", trend="add", damped_trend=True)
                                                .fit(disp=False, maxiter=2000).forecast(h).values,
    "ARIMA(0,1,2) + drift":        lambda x, h: ARIMA(x, order=(0, 1, 2), trend="t").fit().forecast(h).values,
    "RW + drift (full sample)":    rw_drift,
    "RW + post-2022 drift":        lambda x, h: x.iloc[-1] + x.diff().loc["2023-01-01":].mean() * np.arange(1, h + 1),
    "RW + drift + surge terms":    lambda x, h: x.iloc[-1] + sm.OLS(x.diff().dropna(),
                                                X_int.loc[x.index[1:]]).fit().params["const"] * np.arange(1, h + 1),
}

# --- 4. Common rolling-origin evaluation --------------------------------------
H = [1, 12]
origins = y.loc["2024-01-01":y.index[-2]].index
rec = []
for o in origins:
    tr = y.loc[:o]
    for name, f in models.items():
        p = f(tr, 12)
        for h in H:
            t = y.index.get_loc(o) + h
            if t < len(y):
                rec.append((name, h, y.iloc[t] - p[h - 1]))
err = pd.DataFrame(rec, columns=["model", "h", "e"])
acc = (err.groupby(["model", "h"])["e"]
          .agg(RMSE=lambda e: np.sqrt(np.mean(e ** 2)), MAE=lambda e: np.mean(np.abs(e)), n="size")
          .unstack("h"))
acc.columns = [f"{a} h={h}" for a, h in acc.columns]
acc = acc.sort_values("RMSE h=12")
print(f"Common rolling-origin window: origins {origins[0]:%b %Y} - {origins[-1]:%b %Y}")
print(acc.round(3).to_string())

# --- 5. Final model forecast (same as Step 8) ---------------------------------
fit = sm.OLS(dy, X_int).fit()
mu = fit.params["const"]
rng = np.random.default_rng(2027)
B = 10000
future = pd.date_range("2026-11-01", "2027-10-01", freq="MS")
h = len(future)
pool = fit.resid.values[-36:] - fit.resid.values[-36:].mean()
mu_b = mu + rng.choice(fit.resid.values - fit.resid.values.mean(), size=(B, len(fit.resid))).mean(axis=1)
paths = y.iloc[-1] + np.cumsum(rng.choice(pool, size=(B, h)) + mu_b[:, None], axis=1)
lo95, lo80, hi80, hi95 = np.percentile(paths, [2.5, 10, 90, 97.5], axis=0)
point = y.iloc[-1] + mu * np.arange(1, h + 1)
old_mu = dy.mean()                                     # Step 6 full-sample drift, for comparison
old_point = y.iloc[-1] + old_mu * np.arange(1, h + 1)
print(f"\nFinal forecast Oct 2027: {point[-1]:.2f} (80% {lo80[-1]:.2f}-{hi80[-1]:.2f}; 95% {lo95[-1]:.2f}-{hi95[-1]:.2f})")
print(f"Step 6 (full-sample drift) forecast Oct 2027: {old_point[-1]:.2f}")

# --- 6. Chart 1: history and outlook ------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.scatter(y.index, y, s=6, color="black", alpha=0.6, label="Actual (monthly)")
ax.fill_between(future, lo95, hi95, color=BLUE, alpha=0.15, lw=0, label="95% range")
ax.fill_between(future, lo80, hi80, color=BLUE, alpha=0.35, lw=0, label="80% range")
ax.plot([y.index[-1], *future], [y.iloc[-1], *point], color=BLUE, lw=2.2, ls="--", label="Forecast")
for d, t, yy, ha in [("2000-10-01", "Ad boom\n2000 ", 124, "right"), ("2020-01-01", "Jan 2020\ndrop ", 128, "right"),
                     ("2021-10-01", " 2021-22\n surge", 128, "left")]:
    ax.axvline(pd.Timestamp(d), color=ORANGE, lw=0.8, ls=":")
    ax.text(pd.Timestamp(d), yy, t, color=ORANGE, fontsize=8.5, ha=ha)
ax.annotate(f"Oct 2027: {point[-1]:.1f}\n(95%: {lo95[-1]:.1f}-{hi95[-1]:.1f})",
            xy=(future[-1], point[-1]), xytext=(-75, -120), textcoords="offset points", fontsize=9,
            arrowprops=dict(arrowstyle="->", color=BLUE), bbox=dict(boxstyle="round", fc="white", ec=BLUE))
ax.set_title("Advertising agency prices: 31 years of history and the outlook to October 2027", fontsize=11)
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(pd.Timestamp("1995-01-01"), pd.Timestamp("2028-06-01"))
ax.set_ylim(95, 163)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.grid(True, ls=":", alpha=0.6)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/exec1_outlook.png", dpi=200)

# --- 7. Chart 2: accuracy of all candidate models ------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
order = acc.index[::-1]                                # best at the top
for ax, col, title in [(axes[0], "RMSE h=1", "1 month ahead"), (axes[1], "RMSE h=12", "12 months ahead")]:
    vals = acc.loc[order, col]
    colors = [BLUE if m == "RW + drift + surge terms" else GREY for m in order]
    ax.barh(order, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8.5)
    ax.set_title(f"Forecast error (RMSE), {title}", fontsize=10)
    ax.set_xlabel("Index points (lower is better)")
    ax.set_xlim(0, vals.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"All models tested, scored on the same {len(origins)} forecast dates "
             f"({origins[0]:%b %Y} - {origins[-1]:%b %Y}); final model in blue", fontsize=10.5)
fig.tight_layout()
fig.savefig("figures/exec2_accuracy.png", dpi=200)

# --- 8. Chart 3: interval calibration (coverage numbers from Step 7 output) ---
cal = pd.DataFrame({"Step 6 approach\n(full-sample drift,\nnormal intervals)": [96.5, 100.0, 4.77],
                    "Final model\n(surge terms,\nbootstrap intervals)": [81.6, 93.0, 3.15]},
                   index=["80% range", "95% range", "Winkler"])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
x = np.arange(2)
w = 0.36
for i, (name, c) in enumerate(zip(cal.columns, [GREY, BLUE])):
    vals = cal.loc[["80% range", "95% range"], name].values
    bars = axes[0].bar(x + (i - 0.5) * w, vals, w, color=c, label=name.replace("\n", " "))
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v - 4, f"{v:.0f}%", ha="center", fontsize=9,
                     color="white", fontweight="bold")
for tgt, xi in [(80, 0), (95, 1)]:
    axes[0].hlines(tgt, xi - 0.45, xi + 0.45, color="black", ls="--", lw=1)
    axes[0].text(xi + 0.46, tgt, f"target {tgt}%", va="center", fontsize=8)
axes[0].set_xticks(x, ["80% range", "95% range"])
axes[0].set_ylim(50, 105)
axes[0].set_ylabel("How often the actual value fell inside (%)")
axes[0].set_title("Coverage: closer to the target is better", fontsize=10)
axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
wk = cal.loc["Winkler"]
axes[1].bar([0, 1], wk.values, color=[GREY, BLUE], width=0.55)
for i, v in enumerate(wk.values):
    axes[1].text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=9)
axes[1].set_xticks([0, 1], ["Step 6\napproach", "Final\nmodel"])
axes[1].set_title("Interval score (lower is better)", fontsize=10)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/exec3_intervals.png", dpi=200)
plt.show()
