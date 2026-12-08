"""
Step 5: Compare the STL, classical and ETS decompositions on
  (1) residual behaviour,
  (2) out-of-sample forecast errors (MAE/MAD, MSE/MSD, RMSE, MAPE),
  (3) information criteria (AIC, BIC).

How each decomposition becomes a forecasting model
- STL + drift      : STL removes the seasonal component; the seasonally adjusted
                     series is forecast with a random walk with drift, ARIMA(0,1,0) + constant;
                     the last year of the seasonal component is repeated (seasonal naive).
- Classical + drift: same, but the seasonal component is the fixed classical seasonal indices.
- ETS(A,Ad,A)      : forecasts directly from its own state-space model.
- Benchmark        : random walk with drift on the raw series (no seasonal component).
Using the same ARIMA(0,1,0)+drift model for STL and classical means that any difference
between them comes from the decomposition alone. ARIMA(0,1,0)+drift was chosen because
Step 3 found the differenced series behaves like white noise.
"""

# --- 1. Import libraries ------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf

warnings.filterwarnings("ignore")      # silence convergence chatter from repeated refits
pd.set_option("display.width", 160)

# --- 2. Load the data ---------------------------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")
y = df["ppi"]
P = 12                                                     # seasonal period

# --- 3. Forecasting functions (one per method) --------------------------------
def drift_model(x):
    """Random walk with drift: ARIMA(0,1,0) with a constant (trend='t' after differencing)."""
    return ARIMA(x, order=(0, 1, 0), trend="t").fit()

def fc_stl(train, h):
    dec = STL(train, period=P, seasonal=13, robust=True).fit()
    sa = train - dec.seasonal                              # seasonally adjusted series
    m = drift_model(sa)
    seas = np.resize(dec.seasonal.iloc[-P:].values, h)     # repeat last year's seasonal values
    return m.forecast(h).values + seas, m, dec

def fc_classical(train, h):
    dec = seasonal_decompose(train, model="additive", period=P)
    sa = train - dec.seasonal
    m = drift_model(sa)
    # dec.seasonal repeats the same 12 indices; continue the pattern after the last month
    seas = np.resize(dec.seasonal.iloc[-P:].values, h)
    return m.forecast(h).values + seas, m, dec

def fc_ets(train, h):
    m = ETSModel(train, error="add", trend="add", damped_trend=True,
                 seasonal="add", seasonal_periods=P).fit(disp=False, maxiter=2000)
    return m.forecast(h).values, m, None

def fc_drift(train, h):
    m = drift_model(train)
    return m.forecast(h).values, m, None

methods = {"STL + drift": fc_stl, "Classical + drift": fc_classical,
           "ETS(A,Ad,A)": fc_ets, "Benchmark: RW + drift": fc_drift}

# --- 4. Error measures --------------------------------------------------------
def errors(actual, pred):
    e = np.asarray(actual) - np.asarray(pred)
    return {"MAE (MAD)": np.mean(np.abs(e)),
            "MSE (MSD)": np.mean(e ** 2),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE %": np.mean(np.abs(e / np.asarray(actual))) * 100}

# ==============================================================================
# PART A: Residual behaviour (full sample)
# ==============================================================================
# Two kinds of residual are examined:
#   (i)  the decomposition remainder (what the decomposition leaves unexplained);
#   (ii) one-step-ahead forecast residuals of each forecasting model, which are the
#        residuals that matter for forecasting and are comparable across methods.
_, m_stl, d_stl = fc_stl(y, 1)
_, m_cls, d_cls = fc_classical(y, 1)
_, m_ets, _ = fc_ets(y, 1)
_, m_rw, _ = fc_drift(y, 1)

remainders = {"STL": d_stl.resid, "Classical": d_cls.resid.dropna(), "ETS": m_ets.resid}
# ARIMA residuals: drop the first value (it is the unconditioned starting point).
one_step = {"STL + drift": m_stl.resid.iloc[1:], "Classical + drift": m_cls.resid.iloc[1:],
            "ETS(A,Ad,A)": m_ets.resid.iloc[1:], "Benchmark: RW + drift": m_rw.resid.iloc[1:]}

def resid_stats(r):
    lb = acorr_ljungbox(r, lags=[12, 24])
    jb_stat, jb_p = stats.jarque_bera(r)
    return {"n": len(r), "Mean": r.mean(), "Std": r.std(),
            "ACF lag 1": r.autocorr(1),
            "Ljung-Box p (12)": lb["lb_pvalue"].iloc[0],
            "Ljung-Box p (24)": lb["lb_pvalue"].iloc[1],
            "Skew": stats.skew(r), "Excess kurtosis": stats.kurtosis(r),
            "Jarque-Bera p": jb_p}

print("A(i). Decomposition remainders")
print(pd.DataFrame({k: resid_stats(v) for k, v in remainders.items()}).T.round(3).to_string())
print("\nA(ii). One-step-ahead forecast residuals (full sample)")
print(pd.DataFrame({k: resid_stats(v) for k, v in one_step.items()}).T.round(3).to_string())

# Plot: one-step residuals over time and their ACF for each method
fig, axes = plt.subplots(4, 2, figsize=(11, 10), gridspec_kw={"width_ratios": [2, 1]})
for i, (name, r) in enumerate(one_step.items()):
    axes[i, 0].plot(r.index, r, color="#2a6f97", linewidth=0.8)
    axes[i, 0].axhline(0, color="0.4", linewidth=0.8)
    axes[i, 0].set_title(f"{name}: one-step residuals", fontsize=10)
    plot_acf(r, lags=36, ax=axes[i, 1], title=f"ACF: {name}")
    axes[i, 1].title.set_fontsize(10)
    for ax in axes[i]:
        ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig10_residuals.png", dpi=200)

# Plot: residual distributions against a normal curve
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
for ax, (name, r) in zip(axes, one_step.items()):
    ax.hist(r, bins=40, density=True, color="#2a6f97", alpha=0.75)
    xs = np.linspace(r.min(), r.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), color="#d62828", linewidth=1)
    ax.set_title(name, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig11_residual_histograms.png", dpi=200)

# ==============================================================================
# PART B: Out-of-sample forecast errors
# ==============================================================================
# B1. Fixed hold-out: train on Jun 1995 - Oct 2024, forecast the last 24 months
#     (Nov 2024 - Oct 2026) in one go (horizons 1 to 24).
H = 24
train, test = y.iloc[:-H], y.iloc[-H:]
fcasts = {}
for name, f in methods.items():
    fcasts[name] = pd.Series(f(train, H)[0], index=test.index)
holdout = pd.DataFrame({k: errors(test, v) for k, v in fcasts.items()}).T
print(f"\nB1. Fixed hold-out: train to {train.index[-1]:%b %Y}, test {test.index[0]:%b %Y} - {test.index[-1]:%b %Y}")
print(holdout.round(3).to_string())

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(y.loc["2019":].index, y.loc["2019":], color="black", linewidth=1.4, label="Actual")
colors = ["#2a6f97", "#e76f51", "#2a9d8f", "#8d8d8d"]
for (name, fc), c in zip(fcasts.items(), colors):
    ax.plot(fc.index, fc, color=c, linewidth=1.3,
            linestyle="--" if "Benchmark" in name else "-", label=name)
ax.axvline(test.index[0], color="0.5", linestyle=":", linewidth=1)
ax.set_title("24-month hold-out forecasts (training data ends Oct 2024)")
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.legend(frameon=False, fontsize=9)
ax.grid(True, linestyle=":", alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig12_holdout_forecasts.png", dpi=200)

# B2. Rolling origin (time-series cross-validation): refit at each of the last 48
#     forecast origins and record the 1-, 3-, 6- and 12-month-ahead errors.
#     This averages over many starting points, so one unusual month matters less.
horizons = [1, 3, 6, 12]
n_origins = 48
first_origin = len(y) - n_origins - max(horizons) + 1
records = []
for o in range(first_origin, len(y) - min(horizons) + 1):
    tr = y.iloc[:o]
    for name, f in methods.items():
        pred = f(tr, max(horizons))[0]
        for h in horizons:
            if o + h - 1 < len(y):
                records.append((y.index[o - 1], name, h, y.iloc[o + h - 1], pred[h - 1]))
cv = pd.DataFrame(records, columns=["origin", "method", "h", "actual", "pred"])
cv_table = (cv.groupby(["h", "method"])
              .apply(lambda g: pd.Series(errors(g["actual"], g["pred"])))
              .round(3))
print(f"\nB2. Rolling-origin errors (origins from {y.index[first_origin]:%b %Y}; up to {n_origins} forecasts per horizon)")
print(cv_table.to_string())

# B3. Same rolling-origin errors, but only for forecasts made from Jan 2023 onward,
#     i.e. after the 2021-2022 surge, to check that one episode is not driving B2.
post = cv[cv["origin"] >= "2023-01-01"]
post_table = (post.groupby(["h", "method"])
                .apply(lambda g: pd.Series({**errors(g["actual"], g["pred"]), "n": len(g)}))
                .round(3))
print("\nB3. Rolling-origin errors, forecast origins Jan 2023 onward")
print(post_table.to_string())

# ==============================================================================
# PART C: Information criteria
# ==============================================================================
# C1. As reported by each fitted model. These are NOT directly comparable between
#     ETS and the drift models: the drift models are fitted to the seasonally adjusted
#     series (different data), and the parameters used by the decomposition are not counted.
native = pd.DataFrame({
    "STL + drift": {"AIC": m_stl.aic, "BIC": m_stl.bic},
    "Classical + drift": {"AIC": m_cls.aic, "BIC": m_cls.bic},
    "ETS(A,Ad,A)": {"AIC": m_ets.aic, "BIC": m_ets.bic},
    "Benchmark: RW + drift": {"AIC": m_rw.aic, "BIC": m_rw.bic}}).T
print("\nC1. AIC/BIC as reported by statsmodels (not directly comparable; see notes)")
print(native.round(1).to_string())

# C2. Common basis: Gaussian AIC/BIC computed from the one-step residuals on the
#     original scale, with the same sample (Aug 1995 onward) and an explicit parameter count k.
#       AIC = n ln(SSE/n) + 2k        BIC = n ln(SSE/n) + k ln(n)
#     k counts: drift models = drift + variance (2) plus 11 free seasonal values
#     (12 seasonal values that sum to zero). For STL, the seasonal pattern can change
#     every year, so 11 is a lower bound and its true penalty is larger.
#     ETS = alpha, beta, gamma, phi, initial level, initial slope, 11 initial seasonals, variance = 18.
k = {"STL + drift": 13, "Classical + drift": 13, "ETS(A,Ad,A)": 18, "Benchmark: RW + drift": 2}
common = {}
idx = y.index[2:]                                    # align samples (first two months excluded)
for name, r in one_step.items():
    rr = r.reindex(idx).dropna()
    n, sse = len(rr), np.sum(rr ** 2)
    common[name] = {"n": n, "k": k[name],
                    "AIC": n * np.log(sse / n) + 2 * k[name],
                    "BIC": n * np.log(sse / n) + k[name] * np.log(n)}
common = pd.DataFrame(common).T
print("\nC2. AIC/BIC on a common basis (original scale, same sample, explicit k)")
print(common.round(1).to_string())
plt.show()
