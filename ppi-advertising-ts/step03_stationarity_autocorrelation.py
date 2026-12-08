"""
Step 3: Stationarity and autocorrelation checks.

Tests used
- ADF  (Augmented Dickey-Fuller): H0 = the series has a unit root (NOT stationary).
- KPSS (Kwiatkowski-Phillips-Schmidt-Shin): H0 = the series IS stationary.
  Using both guards against the low power of either test alone:
    ADF rejects + KPSS does not reject  -> stationary
    ADF does not reject + KPSS rejects  -> non-stationary
- Ljung-Box: H0 = no autocorrelation up to lag k.
- ACF / PACF plots: show the pattern of autocorrelation by lag.
"""

# --- 1. Import libraries ------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tools.sm_exceptions import InterpolationWarning

# KPSS warns when its statistic is outside the lookup table (p-value is then a bound).
warnings.simplefilter("ignore", InterpolationWarning)

# --- 2. Load the data ---------------------------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")

# --- 3. Build the series to test ----------------------------------------------
series = {
    "Level":                  df["ppi"],
    "First difference":       df["ppi"].diff().dropna(),          # month-to-month change
    "Seasonal difference (12)": df["ppi"].diff(12).dropna(),      # year-over-year change
}

# --- 4. Run ADF and KPSS on each series ---------------------------------------
def run_tests(x, regression):
    """Return ADF and KPSS statistics and p-values.
    regression='ct' includes a constant and trend (used for the level, which trends);
    regression='c' includes a constant only (used for differenced series)."""
    adf_stat, adf_p, *_ = adfuller(x, regression=regression, autolag="AIC", result_object=False)
    kpss_stat, kpss_p, *_ = kpss(x, regression=regression, nlags="auto", result_object=False)
    return adf_stat, adf_p, kpss_stat, kpss_p

rows = []
for name, x in series.items():
    reg = "ct" if name == "Level" else "c"
    adf_stat, adf_p, kpss_stat, kpss_p = run_tests(x, reg)
    verdict = ("Stationary" if adf_p < 0.05 and kpss_p > 0.05 else
               "Non-stationary" if adf_p >= 0.05 and kpss_p <= 0.05 else
               "Mixed / inconclusive")
    rows.append([name, reg, adf_stat, adf_p, kpss_stat, kpss_p, verdict])

results = pd.DataFrame(rows, columns=["Series", "Deterministic terms", "ADF stat", "ADF p",
                                      "KPSS stat", "KPSS p", "Verdict"])
pd.set_option("display.width", 140)
print("Stationarity tests (5% level)")
print(results.round(4).to_string(index=False))
print("Note: KPSS p-values are reported within [0.01, 0.10]; 0.01 means 'below 0.01', 0.10 means 'above 0.10'.")

# --- 5. Ljung-Box test for autocorrelation ------------------------------------
print("\nLjung-Box test (H0: no autocorrelation up to the lag)")
for name in ["Level", "First difference"]:
    lb = acorr_ljungbox(series[name], lags=[6, 12, 24])
    print(f"\n{name}")
    print(lb.round(4).to_string())

# --- 6. Seasonality check: average first difference by calendar month ---------
# If prices are reset at certain times of the year, some months will show larger
# average changes than others.
d = series["First difference"]
by_month = d.groupby(d.index.month).agg(["mean", "std", "count"])
by_month.index.name = "month"
print("\nAverage month-to-month change by calendar month")
print(by_month.round(3).to_string())

# --- 7. Plot: level and first difference --------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
axes[0].plot(df.index, df["ppi"], color="#2a6f97")
axes[0].set_title("Level (index, Jun 1995 = 100)")
axes[1].plot(d.index, d, color="#2a6f97", linewidth=0.9)
axes[1].axhline(0, color="0.4", linewidth=0.8)
axes[1].set_title("First difference (month-to-month change)")
for ax in axes:
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig03_level_vs_difference.png", dpi=200)

# --- 8. Plot: ACF and PACF of the level and of the first difference -----------
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
plot_acf(df["ppi"], lags=48, ax=axes[0, 0], title="ACF: level")
plot_pacf(df["ppi"], lags=48, ax=axes[0, 1], title="PACF: level", method="ywm")
plot_acf(d, lags=48, ax=axes[1, 0], title="ACF: first difference")
plot_pacf(d, lags=48, ax=axes[1, 1], title="PACF: first difference", method="ywm")
for ax in axes.flat:
    ax.set_xlabel("Lag (months)")
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig04_acf_pacf.png", dpi=200)

# --- 9. Plot: average change by calendar month --------------------------------
fig, ax = plt.subplots(figsize=(9, 4.5))
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
ax.bar(months, by_month["mean"], color="#2a6f97")
ax.axhline(0, color="0.4", linewidth=0.8)
ax.set_title("Average month-to-month change by calendar month, 1995-2026")
ax.set_ylabel("Index points")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig05_change_by_month.png", dpi=200)
plt.show()
