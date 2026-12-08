"""
Step 4: Decompose the series into trend, seasonal and remainder components
using three methods:
  (a) STL  - Seasonal-Trend decomposition using LOESS
  (b) Classical moving-average decomposition
  (c) ETS  - Error-Trend-Seasonal exponential smoothing (state-space model)
All three use an additive form (Y = Trend + Seasonal + Remainder) because the
size of the swings does not grow with the level of the series (see Step 3).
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

# Helper: draw four stacked panels (observed, trend, seasonal, remainder).
def plot_components(observed, trend, seasonal, resid, title, filename):
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    parts = [("Observed", observed), ("Trend", trend),
             ("Seasonal", seasonal), ("Remainder", resid)]
    for ax, (name, s) in zip(axes, parts):
        if name == "Remainder":
            ax.scatter(s.index, s, s=6, color="#2a6f97")     # points show isolated outliers
            ax.axhline(0, color="0.4", linewidth=0.8)
        else:
            ax.plot(s.index, s, color="#2a6f97", linewidth=1.2)
        ax.set_ylabel(name)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)

# Helper: strength of trend and seasonality (Hyndman & Athanasopoulos, FPP3 s. 4.3).
# Values near 0 = component is weak; near 1 = component is strong.
def strength(trend, seasonal, resid):
    ok = resid.notna() & trend.notna() & seasonal.notna()
    t, s, r = trend[ok], seasonal[ok], resid[ok]
    f_t = max(0, 1 - r.var() / (t + r).var())
    f_s = max(0, 1 - r.var() / (s + r).var())
    return f_t, f_s

summary = []

# --- 3a. STL decomposition ----------------------------------------------------
# period=12  : monthly data with a yearly cycle
# seasonal=13: length of the seasonal smoother (odd; larger = seasonal pattern changes more slowly)
# robust=True: down-weights outliers (e.g. Oct 2021) so they do not distort trend or seasonality
stl = STL(y, period=12, seasonal=13, robust=True).fit()
plot_components(y, stl.trend, stl.seasonal, stl.resid,
                "STL decomposition (additive, robust, period = 12)",
                "figures/fig06_stl.png")
summary.append(["STL", *strength(stl.trend, stl.seasonal, stl.resid),
                stl.seasonal.max() - stl.seasonal.min(), stl.resid.std()])

# --- 3b. Classical moving-average decomposition -------------------------------
# Trend = centred 2x12 moving average; seasonal = average detrended value for each
# calendar month (the same 12 numbers repeat every year); remainder = what is left.
# The moving average cannot be computed for the first and last 6 months (NaN).
classical = seasonal_decompose(y, model="additive", period=12)
plot_components(y, classical.trend, classical.seasonal, classical.resid,
                "Classical decomposition (additive, 2x12 moving average)",
                "figures/fig07_classical.png")
summary.append(["Classical", *strength(classical.trend, classical.seasonal, classical.resid),
                classical.seasonal.max() - classical.seasonal.min(), classical.resid.std()])

# --- 3c. ETS decomposition ----------------------------------------------------
# ETS(A,Ad,A): additive error, additive damped trend, additive seasonality.
# The fitted model carries three hidden states that are updated every month:
#   level (l_t), slope/trend (b_t) and seasonal (s_t).
# Trend component = level; seasonal component = seasonal state; remainder = one-step errors.
ets = ETSModel(y, error="add", trend="add", damped_trend=True,
               seasonal="add", seasonal_periods=12).fit(disp=False, maxiter=2000)
print(ets.summary().tables[1])                      # smoothing parameters
print(f"ETS AIC = {ets.aic:.1f}")

states = ets.states                                 # DataFrame: level, trend, seasonal
ets_trend = states["level"]
ets_seasonal = states["seasonal"]
ets_resid = ets.resid
plot_components(y, ets_trend, ets_seasonal, ets_resid,
                "ETS(A,Ad,A) decomposition: level, seasonal state, one-step errors",
                "figures/fig08_ets.png")
summary.append(["ETS(A,Ad,A)", *strength(ets_trend, ets_seasonal, ets_resid),
                ets_seasonal.max() - ets_seasonal.min(), ets_resid.std()])

# ETS also gives the slope state: the estimated underlying monthly growth.
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(states.index, states["trend"], color="#2a6f97")
ax.axhline(0, color="0.4", linewidth=0.8)
ax.set_title("ETS slope state (estimated underlying monthly change, index points)")
ax.grid(True, linestyle=":", alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig09_ets_slope.png", dpi=200)

# --- 4. Compare the three decompositions --------------------------------------
comp = pd.DataFrame(summary, columns=["Method", "Trend strength F_T", "Seasonal strength F_S",
                                      "Seasonal range (pts)", "Remainder std (pts)"])
print("\nComparison of decompositions")
print(comp.round(3).to_string(index=False))

# Classical seasonal indices: one value per calendar month.
idx = classical.seasonal.groupby(classical.seasonal.index.month).first()
idx.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
print("\nClassical seasonal indices (index points)")
print(idx.round(3).to_string())
plt.show()
