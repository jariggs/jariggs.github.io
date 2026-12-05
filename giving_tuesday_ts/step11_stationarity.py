"""
Giving Tuesday Time Series Project -- Step 11
Stationarity tests on the remainder from Step 10 (and, for reference, on
the original weekly series).

  ADF  (Augmented Dickey-Fuller): H0 = unit root (NON-stationary).
       Small p -> reject H0 -> evidence of stationarity.
  KPSS (Kwiatkowski-Phillips-Schmidt-Shin): H0 = stationary around a constant.
       Small p -> reject H0 -> evidence of NON-stationarity.
  Using both: ADF rejects + KPSS does not reject = stationary.

Both tests are run with a constant ("c"), the right specification for a
remainder with no trend. ADF is repeated with several lag choices because
the result can depend on the number of lagged differences included.
Note: statsmodels' KPSS p-values come from a table and are capped to the
range 0.01-0.10, so "0.10" means "p >= 0.10".

Input : q11_trend_remainder.csv (Step 10)
Output: step11_stationarity_tests.csv, printed results
Packages: pandas, statsmodels
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import warnings
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.simplefilter("ignore", InterpolationWarning)   # p-value capping notice

df = pd.read_csv("q11_trend_remainder.csv", parse_dates=["week_start"])
series = {"Remainder": df["remainder"], "Original % Yes": df["pct_yes"]}

# ---------------------------------------------------------------------------
# 2. Run the tests
# ---------------------------------------------------------------------------
rows = []
for name, s in series.items():
    s = s.dropna().to_numpy()
    # ADF: lag length chosen by AIC, by BIC, and fixed at 0 and 4 lags
    for lag_label, kw in [("AIC", {"autolag": "AIC"}), ("BIC", {"autolag": "BIC"}),
                          ("0 lags", {"maxlag": 0, "autolag": None}),
                          ("4 lags", {"maxlag": 4, "autolag": None})]:
        stat, p, used, nobs, crit, *_ = adfuller(s, regression="c", **kw)
        rows.append({"series": name, "test": "ADF", "setting": lag_label,
                     "statistic": stat, "p_value": p, "lags": used, "nobs": nobs,
                     "crit_5pct": crit["5%"],
                     "conclusion": "stationary" if p < 0.05 else "unit root not rejected"})
    # KPSS: level stationarity, automatic (data-dependent) bandwidth
    stat, p, used, crit = kpss(s, regression="c", nlags="auto")
    rows.append({"series": name, "test": "KPSS", "setting": "auto lags",
                 "statistic": stat, "p_value": p, "lags": used, "nobs": len(s),
                 "crit_5pct": crit["5%"],
                 "conclusion": "stationary" if p >= 0.05 else "non-stationary"})

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Combined verdict for each series
#    Primary ADF = AIC-selected lags (the data-driven choice); the other lag
#    settings are robustness checks. A 4-lag ADF on ~40 observations has
#    little power, so a failure there alone is not treated as a unit root.
# ---------------------------------------------------------------------------
for name in series:
    r = res[res["series"] == name]
    adf_ok = (r.loc[(r["test"] == "ADF") & (r["setting"] == "AIC"), "p_value"] < 0.05).all()
    kpss_ok = (r.loc[r["test"] == "KPSS", "p_value"] >= 0.05).all()
    n_adf = (r.loc[r["test"] == "ADF", "p_value"] < 0.05).sum()
    verdict = ("stationary (both tests agree)" if adf_ok and kpss_ok else
               "non-stationary (both tests agree)" if not adf_ok and not kpss_ok else
               "inconclusive (tests disagree)")
    print(f"{name}: ADF (AIC) rejects unit root = {adf_ok} "
          f"[rejects in {n_adf} of 4 lag settings]; "
          f"KPSS does not reject stationarity = {kpss_ok} -> {verdict}")

res.round(4).to_csv("step11_stationarity_tests.csv", index=False)
print("Saved step11_stationarity_tests.csv")
