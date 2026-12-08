"""
Step 3: Stationarity tests.

A stationary series has a constant mean, constant variance and an autocorrelation
structure that does not change over time. Most ARIMA-type models assume it.

Tests used (all from statsmodels):
  * ADF  (Augmented Dickey-Fuller)  H0: the series has a unit root (NOT stationary)
  * KPSS (Kwiatkowski-Phillips-Schmidt-Shin)  H0: the series IS stationary
  * Zivot-Andrews  H0: unit root; H1: stationary around ONE structural break
    (useful here because of the 2021-2022 jump seen in Step 2)

ADF and KPSS have opposite null hypotheses, so they are used together:
  ADF rejects + KPSS does not reject -> stationary
  ADF does not reject + KPSS rejects -> not stationary
  both reject / neither rejects      -> inconclusive (e.g. trend- or difference-stationary)
"""

# --- 1. Import libraries ------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss, zivot_andrews
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# KPSS warns when its p-value is outside its lookup table (reported as <0.01 or >0.10).
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*InterpolationWarning.*")
from statsmodels.tools.sm_exceptions import InterpolationWarning
warnings.simplefilter("ignore", InterpolationWarning)

# --- 2. Load the data ---------------------------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")
y = df["ppi"]

# --- 3. Versions of the series to test ----------------------------------------
series = {
    "Level":                          y,
    "Log level":                      np.log(y),
    "First difference":               y.diff().dropna(),
    "First difference of log":        np.log(y).diff().dropna(),
    "Seasonal difference (lag 12)":   y.diff(12).dropna(),
}

# --- 4. Helper that runs ADF and KPSS and returns one row of results ----------
def run_tests(x, regression):
    """regression='c' tests around a constant mean; 'ct' around a linear trend."""
    adf_stat, adf_p, adf_lags, *_ = adfuller(x, regression=regression, autolag="AIC", result_object=False)
    kpss_stat, kpss_p, kpss_lags, _ = kpss(x, regression=regression, nlags="auto", result_object=False)
    adf_ok = adf_p < 0.05          # reject unit root
    kpss_ok = kpss_p >= 0.05       # fail to reject stationarity
    if adf_ok and kpss_ok:
        verdict = "Stationary"
    elif not adf_ok and not kpss_ok:
        verdict = "Not stationary"
    else:
        verdict = "Inconclusive"
    return {"ADF stat": adf_stat, "ADF p": adf_p, "KPSS stat": kpss_stat,
            "KPSS p": kpss_p, "Verdict": verdict}

# --- 5. Run the tests ---------------------------------------------------------
rows = []
for name, x in series.items():
    # Levels have a clear trend, so test them around a trend ('ct') as well.
    specs = ["c", "ct"] if "level" in name.lower() else ["c"]
    for reg in specs:
        r = run_tests(x, reg)
        r["Series"] = name
        r["Deterministic terms"] = "constant" if reg == "c" else "constant + trend"
        rows.append(r)

results = pd.DataFrame(rows).set_index(["Series", "Deterministic terms"])
pd.set_option("display.width", 120)
print("ADF and KPSS results (5% level)")
print(results.round(4).to_string())
results.round(4).to_csv("figures/table03_stationarity.csv")

# --- 6. Zivot-Andrews test: unit root vs. stationarity with one break ---------
print("\nZivot-Andrews test (break in intercept and trend)")
for name in ["Level", "First difference"]:
    x = series[name]
    za_stat, za_p, za_crit, za_lag, za_bp = zivot_andrews(x, regression="ct", autolag="AIC")
    print(f"{name:18s} stat={za_stat:7.3f}  p={za_p:.4f}  "
          f"5% crit={za_crit['5%']:.3f}  break at {x.index[za_bp]:%Y-%m}")

# --- 7. Rolling mean and standard deviation (visual check) --------------------
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for ax, (name, x) in zip(axes, [("Level", y), ("First difference", series["First difference"])]):
    ax.plot(x, color="#2a6f97", lw=1, label=name)
    ax.plot(x.rolling(12).mean(), color="#d62828", lw=1.5, label="12-month rolling mean")
    ax.plot(x.rolling(12).std(), color="#6a4c93", lw=1.5, label="12-month rolling std")
    ax.set_title(name); ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.grid(True, ls=":", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Rolling Mean and Standard Deviation")
fig.tight_layout()
fig.savefig("figures/fig03a_rolling_stats.png", dpi=200)

# --- 8. ACF and PACF of the level and the first difference --------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
plot_acf(y, lags=36, ax=axes[0, 0], title="ACF: Level")
plot_pacf(y, lags=36, ax=axes[0, 1], title="PACF: Level", method="ywm")
plot_acf(series["First difference"], lags=36, ax=axes[1, 0], title="ACF: First difference")
plot_pacf(series["First difference"], lags=36, ax=axes[1, 1], title="PACF: First difference", method="ywm")
fig.tight_layout()
fig.savefig("figures/fig03b_acf_pacf.png", dpi=200)
plt.show()
