"""
Step 4: Decompose the series into trend, seasonal and remainder components
with three methods:
  A. STL  (Seasonal-Trend decomposition using LOESS)
  B. Classical decomposition (centred moving average)
  C. ETS  (Error-Trend-Seasonal state space model)

All three use a 12-month seasonal period and additive components, because the
seasonal swings (Step 3) are small and do not grow with the level of the index.
"""

# --- 1. Import libraries ------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

# --- 2. Load the data ---------------------------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")
y = df["ppi"]

# --- 3. Helpers ---------------------------------------------------------------
def plot_components(observed, trend, seasonal, resid, title, path, trend_label="Trend"):
    """Four stacked panels: observed, trend, seasonal, remainder."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    panels = [("Observed", observed), (trend_label, trend),
              ("Seasonal", seasonal), ("Remainder", resid)]
    for ax, (name, s) in zip(axes, panels):
        if name == "Remainder":
            ax.scatter(s.index, s, s=6, color="#2a6f97")   # points show outliers clearly
            ax.axhline(0, color="0.4", lw=0.8)
        else:
            ax.plot(s, color="#2a6f97", lw=1.2)
        ax.set_ylabel(name)
        ax.grid(True, ls=":", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)

def strength(trend, seasonal, resid):
    """
    Strength of trend and seasonality (Hyndman & Athanasopoulos, FPP3 sec. 4.3):
      F_T = max(0, 1 - Var(R) / Var(T + R))
      F_S = max(0, 1 - Var(R) / Var(S + R))
    Values near 1 mean a strong component; near 0 means a weak one.
    """
    d = pd.concat([trend, seasonal, resid], axis=1).dropna()
    t, s, r = d.iloc[:, 0], d.iloc[:, 1], d.iloc[:, 2]
    f_t = max(0.0, 1 - r.var() / (t + r).var())
    f_s = max(0.0, 1 - r.var() / (s + r).var())
    return f_t, f_s

summary = {}

# --- 4A. STL decomposition ----------------------------------------------------
# period=12   : monthly data with a yearly cycle
# seasonal=13 : length of the seasonal smoother (odd); larger = steadier seasonal pattern
# robust=True : down-weights outliers (e.g. Oct 2021) so they stay in the remainder
#               instead of distorting the trend and seasonal estimates
stl = STL(y, period=12, seasonal=13, robust=True).fit()
plot_components(y, stl.trend, stl.seasonal, stl.resid,
                "STL Decomposition (robust, period = 12)", "figures/fig04a_stl.png")
summary["STL"] = (stl.trend, stl.seasonal, stl.resid)

# --- 4B. Classical (moving average) decomposition -----------------------------
# Trend   = centred 2x12 moving average
# Seasonal= average detrended value for each calendar month (same every year)
# The first and last 6 months have no trend/remainder because the moving
# average needs 6 months on each side.
classical = seasonal_decompose(y, model="additive", period=12)
plot_components(y, classical.trend, classical.seasonal, classical.resid,
                "Classical Additive Decomposition (2x12 moving average)",
                "figures/fig04b_classical.png")
summary["Classical"] = (classical.trend, classical.seasonal, classical.resid)

# --- 4C. ETS decomposition ----------------------------------------------------
# ETS(A, Ad, A): additive error, additive damped trend, additive seasonality.
# The model is estimated by maximum likelihood; its fitted states give
#   level  l_t, slope b_t, and season s_t for every month.
ets = ETSModel(y, error="add", trend="add", damped_trend=True,
               seasonal="add", seasonal_periods=12).fit(disp=False)
print(ets.summary().tables[1])                       # smoothing parameters

states = ets.states                                   # DataFrame: level, trend, seasonal
ets_level = states["level"]
ets_season = states["seasonal"]
ets_resid = ets.resid                                 # one-step-ahead errors
plot_components(y, ets_level, ets_season, ets_resid,
                "ETS(A,Ad,A) Decomposition: level, season, error",
                "figures/fig04c_ets.png", trend_label="Level")
summary["ETS"] = (ets_level, ets_season, ets_resid)
print(f"ETS AIC = {ets.aic:.1f}")

# --- 5. Compare the three methods ---------------------------------------------
rows = []
for name, (t, s, r) in summary.items():
    f_t, f_s = strength(t, s, r)
    rows.append({"Method": name,
                 "Trend strength": f_t,
                 "Seasonal strength": f_s,
                 "Seasonal range": s.max() - s.min(),
                 "Remainder std": r.std()})
comp = pd.DataFrame(rows).set_index("Method").round(3)
print("\nComparison of decompositions")
print(comp.to_string())

# Average seasonal effect by calendar month (STL), to see which months carry the pattern.
by_month = stl.seasonal.groupby(stl.seasonal.index.month).mean().round(3)
by_month.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
print("\nAverage STL seasonal effect by month (index points)")
print(by_month.to_string())

# --- 6. Seasonal components side by side --------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(stl.seasonal["2015":], label="STL", lw=1.4)
ax.plot(classical.seasonal["2015":], label="Classical", lw=1.4)
ax.plot(ets_season["2015":], label="ETS", lw=1.4)
ax.axhline(0, color="0.4", lw=0.8)
ax.set_title("Seasonal Component, 2015-2026: STL vs Classical vs ETS")
ax.set_ylabel("Index points")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, ls=":", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig04d_seasonal_compare.png", dpi=200)
plt.show()
