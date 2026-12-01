"""
Step 8 - Drop the incomplete months, then inspect ACF and PACF.

DECISION: September and October 2026 are dropped. Complaints about recent
incidents are still being filed, so those months are under-counted
(October 2026 averages 3.6 per day against 8.2 in October 2025). The
modelling series ends on 31 August 2026.

Input : data/daily_incident_counts.csv  (Step 3)
Output: data/daily_series_model.csv     (01/01/2000-08/31/2026; used from now on)
        data/stationarity_tests.csv     (ADF and KPSS results)
        fig9_acf_pacf.png               (ACF and PACF for 4 versions of the series)

ACF  (autocorrelation): correlation of the series with itself k days
     earlier, including indirect links through the days in between.
PACF (partial autocorrelation): the correlation at lag k after removing
     the effect of lags 1 to k-1 - the "direct" link only.
Read together they suggest the AR (autoregressive) and MA (moving-average)
terms of an ARIMA-type model. They are only meaningful on a stationary
series (stable mean and variance), so the series is examined:
    1. as-is
    2. after a first difference          y(t) - y(t-1)      (removes level)
    3. after a weekly difference         y(t) - y(t-7)      (removes weekday
                                                             pattern and level)
    4. after both                        weekly diff, then first diff
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

LAST_COMPLETE_DAY = pd.Timestamp("2026-08-31")
NLAGS = 56                      # 8 weeks of daily lags

# ---------------------------------------------------------------------------
# 2. Drop the incomplete months and save the modelling series
# ---------------------------------------------------------------------------
daily = pd.read_csv("data/daily_incident_counts.csv", parse_dates=["date"],
                    index_col="date")["incidents"]
dropped = daily[daily.index > LAST_COMPLETE_DAY]
y = daily[daily.index <= LAST_COMPLETE_DAY].asfreq("D")
assert y.isna().sum() == 0
y.to_csv("data/daily_series_model.csv", header=True)
print(f"Dropped {len(dropped)} days ({dropped.index.min():%m/%d/%Y}-"
      f"{dropped.index.max():%m/%d/%Y}, {dropped.sum()} incidents)")
print(f"Modelling series: {len(y):,} days, "
      f"{y.index.min():%m/%d/%Y} to {y.index.max():%m/%d/%Y}")

# ---------------------------------------------------------------------------
# 3. The four versions of the series
# ---------------------------------------------------------------------------
versions = {
    "As-is": y,
    "First difference (lag 1)": y.diff(1).dropna(),
    "Weekly difference (lag 7)": y.diff(7).dropna(),
    "Weekly + first difference": y.diff(7).diff(1).dropna(),
}

# ---------------------------------------------------------------------------
# 4. Stationarity tests
#    ADF  - null hypothesis: NON-stationary (unit root). Small p => stationary.
#    KPSS - null hypothesis: stationary. Small p => NON-stationary.
#    Stationary when ADF p < 0.05 AND KPSS p > 0.05.
#    KPSS p-values are only tabulated between 0.01 and 0.10; statsmodels
#    warns and reports the boundary when outside that range.
# ---------------------------------------------------------------------------
rows = []
for name, s in versions.items():
    adf_stat, adf_p, *_ = adfuller(s, autolag="AIC", result_object=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, *_ = kpss(s, regression="c", nlags="auto")
    rows.append({"series": name, "adf_stat": adf_stat, "adf_p": adf_p,
                 "kpss_stat": kpss_stat, "kpss_p": kpss_p,
                 "stationary": (adf_p < 0.05) and (kpss_p > 0.05)})
tests = pd.DataFrame(rows)
tests.to_csv("data/stationarity_tests.csv", index=False, float_format="%.4f")
print("\nStationarity tests:")
print(tests.to_string(index=False, float_format="%.4f"))

# ---------------------------------------------------------------------------
# 5. Figure 9 - ACF (left) and PACF (right) for each version
#    Shaded cone = 95% confidence limits; spikes outside it are significant.
#    Dotted vertical lines mark weekly lags 7, 14, 21, ...
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(len(versions), 2, figsize=(14, 13))
for i, (name, s) in enumerate(versions.items()):
    plot_acf(s, lags=NLAGS, ax=axes[i, 0], zero=False, title="", color="#2a6fdb",
             vlines_kwargs={"colors": "#2a6fdb"})
    plot_pacf(s, lags=NLAGS, ax=axes[i, 1], zero=False, method="ywm", title="",
              color="#2a6fdb", vlines_kwargs={"colors": "#2a6fdb"})
    for j, kind in enumerate(["ACF", "PACF"]):
        ax = axes[i, j]
        ax.set_title(f"{kind}: {name}", loc="left", fontsize=11)
        for w in range(7, NLAGS + 1, 7):
            ax.axvline(w, color="#c2410c", linestyle=":", linewidth=0.8)
        ax.set_xlim(0, NLAGS + 1)
        ax.spines[["top", "right"]].set_visible(False)
        if i == len(versions) - 1:
            ax.set_xlabel("Lag (days)  -  dotted lines = weekly lags")
fig.tight_layout()
fig.savefig("fig9_acf_pacf.png", dpi=150)

# ---------------------------------------------------------------------------
# 6. Print the key values used in the interpretation
# ---------------------------------------------------------------------------
from statsmodels.tsa.stattools import acf, pacf
for name in versions:
    s = versions[name]
    a, p = acf(s, nlags=NLAGS, fft=True), pacf(s, nlags=NLAGS, method="ywm")
    print(f"\n{name}  (95% limit about +/-{1.96/np.sqrt(len(s)):.3f})")
    print("  ACF  lags 1-8, 14, 21, 28:",
          [round(float(a[k]), 3) for k in [*range(1, 9), 14, 21, 28]])
    print("  PACF lags 1-8, 14, 21, 28:",
          [round(float(p[k]), 3) for k in [*range(1, 9), 14, 21, 28]])
print("\nSaved fig9_acf_pacf.png")
plt.show()
