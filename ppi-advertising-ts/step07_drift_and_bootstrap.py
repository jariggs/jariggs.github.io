"""
Step 7: Account for the 2021-2022 change in how the index is calculated.

Two questions:
  (1) DRIFT  - Does the full-sample drift overstate future growth because it includes
               the 2021-2022 surge? Three ways to estimate the drift of the random walk:
        D1  Full sample             : average monthly change, Jul 1995 - Oct 2026 (baseline)
        D2  Post-2022 only          : average monthly change, Jan 2023 onward
        D3  Full sample + surge term: random walk with drift plus two intervention terms
              - "surge ramp"   : level rises linearly from Nov 2021 to Feb 2022
                                 (0.25, 0.50, 0.75, 1 then stays at 1); its coefficient is
                                 the total permanent shift in index points
              - "Oct 2021 dip" : one-month additive outlier (the index fell and recovered)
            With these terms the drift is estimated from "normal" months only, while the
            whole 31-year history is still used.
  (2) INTERVALS - Are normal-theory intervals well calibrated? Three interval methods:
        I1  Normal theory            : forecast variance h*s^2 + h^2*se(drift)^2
        I2  Bootstrap, own residuals : simulate future paths by resampling the model's residuals
        I3  Bootstrap, recent 36 mo. : same, but resample only the last 36 residuals
            (assumes the near future looks like the recent, calmer regime)
      Both bootstraps also resample the drift estimate, so parameter uncertainty is included.

Every drift model x interval method combination is evaluated on point accuracy,
interval coverage, interval width and the interval (Winkler) score.
"""

# --- 1. Import libraries ------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
RNG = np.random.default_rng(42)          # fixed seed so bootstrap results are reproducible
B = 5000                                 # number of bootstrap paths

# --- 2. Load the data ---------------------------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")
y = df["ppi"]
dy = y.diff().dropna()                   # monthly changes: the random walk models these

# --- 3. Intervention variables (defined on the LEVEL, then differenced) -------
ramp_level = pd.Series(0.0, index=y.index)
ramp_level.loc["2021-11-01":"2022-02-01"] = [0.25, 0.50, 0.75, 1.00]
ramp_level.loc["2022-03-01":] = 1.0
dip_level = pd.Series(0.0, index=y.index)
dip_level.loc["2021-10-01"] = 1.0
# In differences: the ramp adds 0.25 in each of Nov 2021 - Feb 2022;
# the one-month dip becomes +1 in Oct 2021 and -1 in Nov 2021.
X_int = pd.DataFrame({"surge_ramp": ramp_level.diff(), "oct2021_dip": dip_level.diff()}).dropna()

# --- 4. The three drift models ------------------------------------------------
# Each returns (drift, standard error of drift, residuals). For a random walk with
# drift, fitting by OLS on the monthly changes is equivalent to ARIMA(0,1,0) + constant.
def drift_full(d):
    r = sm.OLS(d, np.ones(len(d))).fit()
    return r.params.iloc[0], r.bse.iloc[0], r.resid

def drift_post2022(d):
    d = d.loc["2023-01-01":]
    r = sm.OLS(d, np.ones(len(d))).fit()
    return r.params.iloc[0], r.bse.iloc[0], r.resid

def drift_intervention(d):
    X = sm.add_constant(X_int.loc[d.index])
    r = sm.OLS(d, X).fit()
    return r.params["const"], r.bse["const"], r.resid

drift_models = {"D1 Full-sample drift": drift_full,
                "D2 Post-2022 drift": drift_post2022,
                "D3 Drift + surge terms": drift_intervention}

# --- 5. Full-sample estimates -------------------------------------------------
print("Drift estimates (index points per month)")
rows = []
for name, f in drift_models.items():
    mu, se, res = f(dy)
    rows.append([name, len(res), mu, se, mu - 1.96 * se, mu + 1.96 * se,
                 (1 + mu / y.iloc[-1]) ** 12 * 100 - 100, res.std(),
                 stats.kurtosis(res)])
est = pd.DataFrame(rows, columns=["Model", "n", "Drift", "SE", "95% lo", "95% hi",
                                  "Implied annual % now", "Resid std", "Excess kurtosis"])
print(est.round(4).to_string(index=False))

print("\nIntervention model (D3): full regression output")
fit3 = sm.OLS(dy, sm.add_constant(X_int)).fit()
print(fit3.summary().tables[1])
print(f"Surge: estimated permanent level shift = {fit3.params['surge_ramp']:.2f} index points")

# Is the drift different before and after the surge? Two-sample t-test on monthly changes,
# excluding the surge months themselves.
pre = dy.loc[:"2021-09-01"]
post = dy.loc["2023-01-01":]
t, p = stats.ttest_ind(pre, post, equal_var=False)
print(f"\nMean monthly change before Oct 2021 = {pre.mean():.4f} (n={len(pre)}); "
      f"from Jan 2023 = {post.mean():.4f} (n={len(post)}); Welch t = {t:.2f}, p = {p:.3f}")

# --- 6. Forecast + interval functions -----------------------------------------
LEVELS = [0.80, 0.95]

def intervals(last, mu, se, resid, h, method):
    """Return point forecasts and {level: (lower, upper)} for horizons 1..h."""
    steps = np.arange(1, h + 1)
    point = last + mu * steps
    out = {}
    if method == "I1 Normal":
        s = resid.std(ddof=1)
        sd = np.sqrt(steps * s ** 2 + steps ** 2 * se ** 2)
        for lv in LEVELS:
            z = stats.norm.ppf(0.5 + lv / 2)
            out[lv] = (point - z * sd, point + z * sd)
        return point, out
    pool = resid.values if method == "I2 Bootstrap (own)" else resid.values[-36:]
    pool = pool - pool.mean()                                   # centre: drift carries the mean
    # drift uncertainty: resample the drift's own residuals and shift the drift by their mean
    mu_b = mu + RNG.choice(resid.values - resid.values.mean(), size=(B, len(resid))).mean(axis=1)
    shocks = RNG.choice(pool, size=(B, h))
    paths = last + np.cumsum(shocks + mu_b[:, None], axis=1)
    for lv in LEVELS:
        lo, hi = np.percentile(paths, [50 - lv * 50, 50 + lv * 50], axis=0)
        out[lv] = (lo, hi)
    return point, out

interval_methods = ["I1 Normal", "I2 Bootstrap (own)", "I3 Bootstrap (recent 36)"]

def winkler(y_true, lo, hi, level):
    """Interval score: width plus a penalty when the outcome falls outside. Lower is better."""
    a = 1 - level
    return (hi - lo) + (2 / a) * np.maximum(lo - y_true, 0) + (2 / a) * np.maximum(y_true - hi, 0)

# --- 7. Fixed hold-out: train to Oct 2024, test Nov 2024 - Oct 2026 -----------
H = 24
cut = y.index[-H - 1]
y_tr, y_te = y.loc[:cut], y.iloc[-H:]
d_tr = dy.loc[:cut]
print(f"\nFixed hold-out: training ends {cut:%b %Y}; test {y_te.index[0]:%b %Y} - {y_te.index[-1]:%b %Y}")
rows, hold_paths = [], {}
for dname, f in drift_models.items():
    mu, se, res = f(d_tr)
    for im in interval_methods:
        point, iv = intervals(y_tr.iloc[-1], mu, se, res, H, im)
        e = y_te.values - point
        lo95, hi95 = iv[0.95]
        lo80, hi80 = iv[0.80]
        rows.append([dname, im, mu, np.mean(np.abs(e)), np.mean(e ** 2), np.sqrt(np.mean(e ** 2)),
                     np.mean(np.abs(e / y_te.values)) * 100,
                     np.mean((y_te.values >= lo80) & (y_te.values <= hi80)) * 100,
                     np.mean((y_te.values >= lo95) & (y_te.values <= hi95)) * 100,
                     np.mean(hi95 - lo95), np.mean(winkler(y_te.values, lo95, hi95, 0.95))])
        hold_paths[(dname, im)] = (point, iv)
hold = pd.DataFrame(rows, columns=["Drift model", "Intervals", "Drift", "MAE (MAD)", "MSE (MSD)", "RMSE",
                                   "MAPE %", "Cover80 %", "Cover95 %", "Width95", "Winkler95"])
print(hold.round(3).to_string(index=False))

# --- 8. Rolling origin: origins Jan 2024 - Sep 2026 ---------------------------
# D2 needs post-2022 data, so the first origin is Jan 2024 (12 months of post-2022 changes).
horizons = [1, 3, 6, 12]
rec = []
origins = y.loc["2024-01-01":y.index[-2]].index
for o in origins:
    d_o = dy.loc[:o]
    last = y.loc[o]
    for dname, f in drift_models.items():
        mu, se, res = f(d_o)
        for im in interval_methods:
            point, iv = intervals(last, mu, se, res, 12, im)
            for h in horizons:
                t_idx = y.index.get_loc(o) + h
                if t_idx < len(y):
                    a = y.iloc[t_idx]
                    lo80, hi80 = iv[0.80][0][h - 1], iv[0.80][1][h - 1]
                    lo95, hi95 = iv[0.95][0][h - 1], iv[0.95][1][h - 1]
                    rec.append((o, dname, im, h, a, point[h - 1],
                                lo80 <= a <= hi80, lo95 <= a <= hi95, hi95 - lo95,
                                winkler(a, lo95, hi95, 0.95), winkler(a, lo80, hi80, 0.80)))
cv = pd.DataFrame(rec, columns=["origin", "drift", "intervals", "h", "actual", "pred",
                                "in80", "in95", "width95", "W95", "W80"])

# Point accuracy depends only on the drift model (identical across interval methods).
pt = cv[cv["intervals"] == "I1 Normal"]
acc = (pt.groupby(["h", "drift"])
         .apply(lambda g: pd.Series({
             "MAE (MAD)": np.mean(np.abs(g.actual - g.pred)),
             "MSE (MSD)": np.mean((g.actual - g.pred) ** 2),
             "RMSE": np.sqrt(np.mean((g.actual - g.pred) ** 2)),
             "MAPE %": np.mean(np.abs((g.actual - g.pred) / g.actual)) * 100,
             "Mean error": np.mean(g.actual - g.pred),          # negative = over-forecasting
             "n": len(g)}))
         .round(3))
print(f"\nRolling-origin point accuracy, origins {origins[0]:%b %Y} - {origins[-1]:%b %Y}")
print(acc.to_string())

calib = (cv.groupby(["h", "drift", "intervals"])
           .agg(cover80=("in80", "mean"), cover95=("in95", "mean"),
                width95=("width95", "mean"), winkler80=("W80", "mean"), winkler95=("W95", "mean"))
           .round(3))
calib[["cover80", "cover95"]] = (calib[["cover80", "cover95"]] * 100).round(1)
print("\nRolling-origin interval calibration (targets: cover80 = 80, cover95 = 95; lower Winkler is better)")
print(calib.to_string())

# Overall interval score, averaged over horizons, for a one-line ranking
rank = (cv.groupby(["drift", "intervals"])
          .agg(cover80=("in80", "mean"), cover95=("in95", "mean"),
               winkler80=("W80", "mean"), winkler95=("W95", "mean"))
          .sort_values("winkler95"))
rank[["cover80", "cover95"]] *= 100
print("\nAll horizons pooled: ranked by 95% Winkler score")
print(rank.round(2).to_string())

# Point-accuracy significance: Diebold-Mariano vs D1 (h = 1 and 12)
def dm_test(e1, e2, h):
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n, dbar = len(d), d.mean()
    gamma = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    # Bartlett (Newey-West) weights keep the long-run variance positive
    var = (gamma[0] + 2 * sum((1 - k / h) * gamma[k] for k in range(1, h))) / n
    st = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return st, 2 * stats.t.sf(abs(st), df=n - 1)

print("\nDiebold-Mariano vs D1 (negative = more accurate than D1)")
for h in horizons:
    sub = pt[pt.h == h]
    base = sub[sub.drift == "D1 Full-sample drift"].set_index("origin")
    for dname in list(drift_models)[1:]:
        oth = sub[sub.drift == dname].set_index("origin")
        s, pv = dm_test(oth.actual - oth.pred, base.actual - base.pred, h)
        print(f"  h={h:>2}  {dname:<24} DM = {s:6.2f}  p = {pv:.3f}")

# --- 9. Figures ---------------------------------------------------------------
# 9a. Monthly changes (faded), their 24-month rolling average, and the three drift estimates
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(dy.index, dy, color="0.8", linewidth=0.7, label="Monthly change")
ax.plot(dy.index, dy.rolling(24).mean(), color="black", linewidth=1.3,
        label="24-month rolling average of monthly change")
ax.axvspan(pd.Timestamp("2021-10-01"), pd.Timestamp("2022-02-01"), color="#e76f51", alpha=0.2,
           label="Surge (Oct 2021 - Feb 2022)")
cols = {"D1 Full-sample drift": "#2a6f97", "D2 Post-2022 drift": "#2a9d8f", "D3 Drift + surge terms": "#c27c0e"}
for name, f in drift_models.items():
    mu = f(dy)[0]
    span = dy.loc["2023-01-01":].index if name.startswith("D2") else dy.index
    ax.hlines(mu, span[0], span[-1], color=cols[name], linewidth=2,
              linestyle="-" if name.startswith("D1") else "--", label=f"{name}: {mu:.3f}")
ax.set_ylim(-0.4, 0.8)
ax.set_title("Monthly change, its 24-month average and three drift estimates (y-axis zoomed to -0.4 to 0.8)")
ax.set_ylabel("Index points")
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
ax.grid(True, linestyle=":", alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig17_drift_estimates.png", dpi=200)

# 9b. Interval calibration: coverage vs target by horizon; one column per drift model
im_cols = {"I1 Normal": "#8d8d8d", "I2 Bootstrap (own)": "#2a6f97", "I3 Bootstrap (recent 36)": "#d62828"}
cal = calib.reset_index()
fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey="row")
for j, dname in enumerate(drift_models):
    for i, (lv, col) in enumerate([(80, "cover80"), (95, "cover95")]):
        ax = axes[i, j]
        for im in interval_methods:
            g = cal[(cal.drift == dname) & (cal.intervals == im)]
            ax.plot(g["h"], g[col], marker="o", color=im_cols[im], label=im)
        ax.axhline(lv, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{dname}: {lv}% intervals", fontsize=9.5)
        ax.set_xticks(horizons)
        ax.grid(True, linestyle=":", alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 1:
            ax.set_xlabel("Horizon (months)")
    axes[0, 0].set_ylabel("Coverage % (target 80)")
    axes[1, 0].set_ylabel("Coverage % (target 95)")
axes[1, 0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig("figures/fig18_interval_coverage.png", dpi=200)

# 9c. Final 12-month forecasts: recommended model with normal vs bootstrap intervals
h_out = 12
future = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), periods=h_out, freq="MS")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
final_rows = []
for ax, im in zip(axes, interval_methods):
    ax.plot(y.loc["2023":].index, y.loc["2023":], color="black", linewidth=1.3)
    for dname, f in drift_models.items():
        mu, se, res = f(dy)
        point, iv = intervals(y.iloc[-1], mu, se, res, h_out, im)
        final_rows.append([dname, im, point[-1], iv[0.80][0][-1], iv[0.80][1][-1],
                           iv[0.95][0][-1], iv[0.95][1][-1]])
        if dname == "D3 Drift + surge terms":
            ax.fill_between(future, *iv[0.95], color="#e9c46a", alpha=0.25, label="D3 95%")
            ax.fill_between(future, *iv[0.80], color="#e9c46a", alpha=0.5, label="D3 80%")
        ax.plot(future, point, color=cols[dname], linewidth=1.6,
                linestyle="-" if dname.startswith("D3") else "--", label=dname)
    ax.set_title(f"Intervals for D3: {im}", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Index (Jun 1995 = 100)")
axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig19_final_forecast_intervals.png", dpi=200)

final = pd.DataFrame(final_rows, columns=["Drift model", "Intervals", "Oct 2027 forecast",
                                          "lo80", "hi80", "lo95", "hi95"])
final["Width95"] = final["hi95"] - final["lo95"]
print(f"\n12-month-ahead forecast for {future[-1]:%b %Y} (last actual {y.iloc[-1]:.2f}, {y.index[-1]:%b %Y})")
print(final.round(2).to_string(index=False))
plt.show()
