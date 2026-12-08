"""
Step 6: Fit and compare three non-seasonal forecasting models
  (1) Random walk with drift        ARIMA(0,1,0) + constant
  (2) ARIMA(p,1,q) + constant       order chosen by AIC on the training sample only
  (3) Damped-trend model            Holt's damped trend, ETS(A,Ad,N)
Step 5 showed that seasonality adds nothing, so none of these has a seasonal term.

Evaluation
  A. Fitted parameters and residual diagnostics (full sample)
  B. Information criteria (AIC, AICc, BIC)
  C. Out-of-sample accuracy: fixed 24-month hold-out and rolling origin (h = 1, 3, 6, 12)
  D. Diebold-Mariano tests: are accuracy differences statistically significant?
  E. Prediction-interval coverage: do 80% / 95% intervals contain the outcome as often as claimed?
  F. Final 12-month forecast from the recommended model
"""

# --- 1. Import libraries ------------------------------------------------------
import itertools
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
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

H = 24                                  # hold-out length (Nov 2024 - Oct 2026)
train, test = y.iloc[:-H], y.iloc[-H:]

# --- 3. Choose the ARIMA(p,1,q) order on the TRAINING sample only -------------
# Using only training data avoids letting the hold-out influence the model choice.
# trend="t" with d=1 means a constant in the differenced series, i.e. drift.
grid = []
for p, q in itertools.product(range(4), range(4)):
    try:
        r = ARIMA(train, order=(p, 1, q), trend="t").fit()
        grid.append((p, q, r.aic, r.bic))
    except Exception:
        pass
grid = pd.DataFrame(grid, columns=["p", "q", "AIC", "BIC"]).sort_values("AIC")
print("ARIMA(p,1,q) order search on training data (top 8 by AIC)")
print(grid.head(8).round(2).to_string(index=False))
P_BEST, Q_BEST = int(grid.iloc[0]["p"]), int(grid.iloc[0]["q"])
ARIMA_NAME = f"ARIMA({P_BEST},1,{Q_BEST}) + drift"
print(f"Selected: {ARIMA_NAME}")

# --- 4. Model definitions -----------------------------------------------------
# Each fit function returns a fitted results object; each forecast function returns
# the point forecast and 80% / 95% prediction intervals for horizons 1..h.
def fit_rw(x):
    return ARIMA(x, order=(0, 1, 0), trend="t").fit()

def fit_arima(x):
    return ARIMA(x, order=(P_BEST, 1, Q_BEST), trend="t").fit()

def fit_damped(x):
    return ETSModel(x, error="add", trend="add", damped_trend=True).fit(disp=False, maxiter=2000)

def forecast(res, h):
    if isinstance(res.model, ETSModel):
        pred = res.get_prediction(start=res.nobs, end=res.nobs + h - 1)
        f80 = pred.summary_frame(alpha=0.20)
        f95 = pred.summary_frame(alpha=0.05)
        return (f80["mean"].values, f80["pi_lower"].values, f80["pi_upper"].values,
                f95["pi_lower"].values, f95["pi_upper"].values)
    fc = res.get_forecast(h)
    ci80, ci95 = fc.conf_int(alpha=0.20).values, fc.conf_int(alpha=0.05).values
    return fc.predicted_mean.values, ci80[:, 0], ci80[:, 1], ci95[:, 0], ci95[:, 1]

models = {"RW + drift": fit_rw, ARIMA_NAME: fit_arima, "Damped trend ETS(A,Ad,N)": fit_damped}

def errors(actual, pred):
    e = np.asarray(actual) - np.asarray(pred)
    return {"MAE (MAD)": np.mean(np.abs(e)), "MSE (MSD)": np.mean(e ** 2),
            "RMSE": np.sqrt(np.mean(e ** 2)),
            "MAPE %": np.mean(np.abs(e / np.asarray(actual))) * 100}

# ==============================================================================
# A. Full-sample fits: parameters and residual diagnostics
# ==============================================================================
full = {name: f(y) for name, f in models.items()}
for name, res in full.items():
    print(f"\n--- {name}: estimated parameters ---")
    # ETS returns an unnamed array, so attach the parameter names explicitly
    print(pd.Series(np.asarray(res.params), index=res.param_names).round(4).to_string())

def resid_stats(r):
    lb = acorr_ljungbox(r, lags=[12, 24])
    return {"Mean": r.mean(), "Std": r.std(), "ACF lag 1": r.autocorr(1),
            "Ljung-Box p (12)": lb["lb_pvalue"].iloc[0], "Ljung-Box p (24)": lb["lb_pvalue"].iloc[1],
            "Excess kurtosis": stats.kurtosis(r), "Jarque-Bera p": stats.jarque_bera(r)[1]}

# Drop the first two residuals (start-up values) so all models use the same months.
resid = {name: res.resid.iloc[2:] for name, res in full.items()}
print("\nA. One-step residual diagnostics (full sample)")
print(pd.DataFrame({k: resid_stats(v) for k, v in resid.items()}).T.round(3).to_string())

fig, axes = plt.subplots(3, 2, figsize=(11, 8), gridspec_kw={"width_ratios": [2, 1]})
for i, (name, r) in enumerate(resid.items()):
    axes[i, 0].plot(r.index, r, color="#2a6f97", linewidth=0.8)
    axes[i, 0].axhline(0, color="0.4", linewidth=0.8)
    axes[i, 0].set_title(f"{name}: one-step residuals", fontsize=10)
    plot_acf(r, lags=36, ax=axes[i, 1], title=f"ACF: {name}")
    axes[i, 1].title.set_fontsize(10)
    for ax in axes[i]:
        ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig13_model_residuals.png", dpi=200)

# ==============================================================================
# B. Information criteria
# ==============================================================================
# B1. The two ARIMA models share the same likelihood, so their AIC/BIC compare directly.
# B2. ETS uses a different likelihood set-up, so all three are also put on a common basis:
#     Gaussian AIC/BIC from the one-step residuals, same months, k = estimated parameters
#     (+1 for the error variance).
#       RW + drift: drift, variance                                  k = 2
#       ARIMA(p,1,q)+drift: p AR + q MA + drift + variance          k = p + q + 2
#       Damped trend: alpha, beta, phi, initial level, initial slope, variance  k = 6
kk = {"RW + drift": 2, ARIMA_NAME: P_BEST + Q_BEST + 2, "Damped trend ETS(A,Ad,N)": 6}
ic = {}
for name, r in resid.items():
    n, sse, k = len(r), np.sum(r ** 2), kk[name]
    aic = n * np.log(sse / n) + 2 * k
    ic[name] = {"k": k, "statsmodels AIC": full[name].aic, "statsmodels BIC": full[name].bic,
                "Common AIC": aic, "Common AICc": aic + 2 * k * (k + 1) / (n - k - 1),
                "Common BIC": n * np.log(sse / n) + k * np.log(n)}
print("\nB. Information criteria (lower is better; compare within a column)")
print(pd.DataFrame(ic).T.round(1).to_string())

# ==============================================================================
# C. Out-of-sample accuracy
# ==============================================================================
# C1. Fixed hold-out: fit to Jun 1995 - Oct 2024, forecast Nov 2024 - Oct 2026.
hold = {}
for name, f in models.items():
    hold[name] = forecast(f(train), H)
print(f"\nC1. Fixed 24-month hold-out ({test.index[0]:%b %Y} - {test.index[-1]:%b %Y})")
print(pd.DataFrame({k: errors(test, v[0]) for k, v in hold.items()}).T.round(3).to_string())

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(y.loc["2021":].index, y.loc["2021":], color="black", linewidth=1.4, label="Actual")
for (name, v), c in zip(hold.items(), ["#8d8d8d", "#2a6f97", "#e76f51"]):
    ax.plot(test.index, v[0], color=c, linewidth=1.4, label=name)
    ax.fill_between(test.index, v[3], v[4], color=c, alpha=0.10)
ax.axvline(test.index[0], color="0.5", linestyle=":", linewidth=1)
ax.set_title("24-month hold-out forecasts with 95% prediction intervals (training ends Oct 2024)")
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig14_model_holdout.png", dpi=200)

# C2. Rolling origin: refit at every month from Dec 2021, forecast 1-12 months ahead,
#     and record point forecasts and interval hits.
horizons = [1, 3, 6, 12]
first_origin = len(y) - 48 - 12 + 1
rec = []
for o in range(first_origin, len(y)):
    tr = y.iloc[:o]
    for name, f in models.items():
        mean, l80, u80, l95, u95 = forecast(f(tr), 12)
        for h in horizons:
            t = o + h - 1
            if t < len(y):
                a = y.iloc[t]
                rec.append((y.index[o - 1], name, h, a, mean[h - 1],
                            l80[h - 1] <= a <= u80[h - 1], l95[h - 1] <= a <= u95[h - 1],
                            u95[h - 1] - l95[h - 1]))
cv = pd.DataFrame(rec, columns=["origin", "model", "h", "actual", "pred", "in80", "in95", "width95"])

def table_for(d):
    return (d.groupby(["h", "model"])
             .apply(lambda g: pd.Series({**errors(g["actual"], g["pred"]), "n": len(g)}))
             .round(3))

print(f"\nC2. Rolling-origin errors, origins {cv['origin'].min():%b %Y} - {cv['origin'].max():%b %Y}")
print(table_for(cv).to_string())
post = cv[cv["origin"] >= "2023-01-01"]
print("\nC3. Rolling-origin errors, origins Jan 2023 onward (after the 2021-2022 surge)")
print(table_for(post).to_string())

# Plot: RMSE by horizon for both windows
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, d, title in [(axes[0], cv, "Origins Nov 2021 onward"), (axes[1], post, "Origins Jan 2023 onward")]:
    t = d.groupby(["model", "h"]).apply(lambda g: np.sqrt(np.mean((g["actual"] - g["pred"]) ** 2)))
    for (name, c) in zip(models, ["#8d8d8d", "#2a6f97", "#e76f51"]):
        ax.plot(horizons, t.loc[name].values, marker="o", color=c, label=name)
    ax.set_title(f"Rolling-origin RMSE by horizon: {title}", fontsize=10)
    ax.set_xlabel("Forecast horizon (months)")
    ax.set_ylabel("RMSE (index points)")
    ax.set_xticks(horizons)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig("figures/fig15_rmse_by_horizon.png", dpi=200)

# ==============================================================================
# D. Diebold-Mariano tests (squared-error loss, Harvey-Leybourne-Newbold correction)
# ==============================================================================
# H0: the two models are equally accurate. Negative statistic = first model more accurate.
def dm_test(e1, e2, h):
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    dbar = d.mean()
    # long-run variance with autocovariances up to lag h-1 (multi-step errors overlap)
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    stat = dbar / np.sqrt(var) if var > 0 else np.nan
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)          # HLN small-sample correction
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)

print("\nD. Diebold-Mariano tests vs RW + drift (negative = better than RW + drift)")
rows = []
for label, d in [("Nov 2021 onward", cv), ("Jan 2023 onward", post)]:
    for h in horizons:
        sub = d[d["h"] == h]
        base = sub[sub["model"] == "RW + drift"].set_index("origin")
        for name in list(models)[1:]:
            other = sub[sub["model"] == name].set_index("origin")
            e_o = other["actual"] - other["pred"]
            e_b = base["actual"] - base["pred"]
            s, pv = dm_test(e_o, e_b.loc[e_o.index], h)
            rows.append([label, h, name, s, pv])
print(pd.DataFrame(rows, columns=["Window", "h", "Model", "DM stat", "p-value"]).round(3).to_string(index=False))

# ==============================================================================
# E. Prediction-interval coverage (rolling origin, Nov 2021 onward)
# ==============================================================================
# A well-calibrated 80% interval should contain the actual value about 80% of the time.
cov = (cv.groupby(["h", "model"])
         .agg(cover80=("in80", "mean"), cover95=("in95", "mean"), avg_width95=("width95", "mean"))
         .round(3))
cov[["cover80", "cover95"]] *= 100
print("\nE. Empirical coverage of prediction intervals, % (target 80 and 95)")
print(cov.to_string())
cov_post = (post.groupby(["h", "model"])
              .agg(cover80=("in80", "mean"), cover95=("in95", "mean"), avg_width95=("width95", "mean"))
              .round(3))
cov_post[["cover80", "cover95"]] *= 100
print("\nE2. Coverage, origins Jan 2023 onward")
print(cov_post.to_string())

# ==============================================================================
# E3. Forecast combination: equal-weight average of RW + drift and the damped trend.
#     Averaging forecasts from models that fail in different ways often beats both.
# ==============================================================================
comb = (cv[cv["model"].isin(["RW + drift", "Damped trend ETS(A,Ad,N)"])]
          .groupby(["origin", "h"]).agg(actual=("actual", "first"), pred=("pred", "mean"))
          .reset_index())
comb["model"] = "Combination (RW + damped)"
print("\nE3. Equal-weight combination of RW + drift and damped trend: rolling-origin errors")
print("Origins Nov 2021 onward")
print(table_for(comb).to_string())
print("Origins Jan 2023 onward")
print(table_for(comb[comb["origin"] >= "2023-01-01"]).to_string())
comb_hold = (hold["RW + drift"][0] + hold["Damped trend ETS(A,Ad,N)"][0]) / 2
print("Fixed 24-month hold-out:", {k: round(float(v), 3) for k, v in errors(test, comb_hold).items()})

# ==============================================================================
# F. Final forecast: Nov 2026 - Oct 2027 from all three models (full sample)
# ==============================================================================
h_out = 12
future = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h_out, freq="MS")
final = {name: forecast(res, h_out) for name, res in full.items()}
out = pd.DataFrame({name: v[0] for name, v in final.items()}, index=future)
print("\nF. 12-month forecasts from the full sample")
print(out.round(2).to_string())
best = "RW + drift"
fb = final[best]
print(f"\n{best}: forecast with intervals")
print(pd.DataFrame({"forecast": fb[0], "lo80": fb[1], "hi80": fb[2], "lo95": fb[3], "hi95": fb[4]},
                   index=future).round(2).to_string())

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(y.loc["2021":].index, y.loc["2021":], color="black", linewidth=1.4, label="Actual")
ax.fill_between(future, fb[3], fb[4], color="#2a6f97", alpha=0.15, label="95% interval")
ax.fill_between(future, fb[1], fb[2], color="#2a6f97", alpha=0.30, label="80% interval")
ax.plot(future, fb[0], color="#2a6f97", linewidth=1.6, label=f"{best} forecast")
for (name, v), c in zip(list(final.items())[1:], ["#e9c46a", "#e76f51"]):
    ax.plot(future, v[0], color=c, linewidth=1.2, linestyle="--", label=name)
ax.set_title("12-month forecast, Nov 2026 - Oct 2027")
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig16_final_forecast.png", dpi=200)
plt.show()
