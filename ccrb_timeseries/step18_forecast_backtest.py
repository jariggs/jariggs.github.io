"""
Step 18 - Which model predicts best? Rolling-origin forecast backtest.

Input : data/daily_series_model.csv (Step 8), data/count_model_design.csv
        (Step 12: holiday, around-holiday, event and Fourier columns)
Output: data/forecast_backtest.csv          (every forecast)
        data/forecast_accuracy.csv          (accuracy by model and horizon)
        data/forecast_coverage.csv          (interval coverage)
        fig25_forecast_backtest.png

Prediction is judged differently from explanation: a forecast may only
use information available on the day it is made. Model E (Steps 12-16)
cannot be used as it is, because its level segments and spline were found
from ALL the data, and a spline cannot be extended past the data.

Rolling origin: a forecast is made every 28 days from 4 Jan 2016 to June
2026. Each time, models are refitted on data before the origin only, and
predict the next 91 days (or up to 31 Aug 2026). Accuracy is reported for
horizons 1-7 days, 8-28 days and 29-91 days ahead.

Known in advance: the calendar (weekday, day of year, holidays and
around-holiday days). NOT known in advance: one-off events, so event
indicators are used when fitting on past data but set to 0 in forecasts.

Candidates
  1. Seasonal naive: same weekday last week.
  2. Seasonal naive, 4-week mean: mean of the last 4 same weekdays.
  3. ETS (Holt-Winters): level + multiplicative weekly season, no trend,
     fitted to the last 3 years of (count + 1).
  4. SARIMAX: log(count + 1) with (1,0,1)(0,1,1) period 7 (Step 8),
     inputs = yearly Fourier terms, holidays, around-holiday days, events;
     last 3 years. Forecast mean = exp(mean + variance/2) - 1.
  5. Model E adapted for forecasting ("NB multiplier"):
     a) negative binomial regression on past data with model E's
        weekday, yearly, holiday, around-holiday and event terms, and a
        12-month spline for the past level. Observations are weighted by
        recency (half-life 3 years) so the weekday pattern can drift
        (replacing the hindsight-based July 2020 switch).
     b) forecast = recent level x calendar multipliers, where recent level
        = sum(count) / sum(multiplier) over the last 56 non-event days.
     Intervals: negative binomial quantiles.
  6. LightGBM (gradient-boosted trees, Poisson loss): one model for all
     horizons. Features: horizon; recent levels at the origin (means of
     the last 7, 28, 91, 365 days and of the last 4 same weekdays);
     weekday, day of year, month; holiday, around-holiday and event flags.
     Trained on past (origin, target) pairs, 3 random horizons per day.
"""

# ---------------------------------------------------------------------------
# 1. Imports, data, settings
# ---------------------------------------------------------------------------
import sys
import time
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import lightgbm as lgb
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")
HORIZON = 91
STEP = 28
FIRST_ORIGIN = pd.Timestamp("2016-01-04")
WINDOW_TS = 3 * 365          # ETS / SARIMAX training window (days)
LEVEL_DAYS = 56              # recent-level window for the NB multiplier model
HALF_LIFE = 3 * 365          # recency weighting for the NB multiplier model
BUCKETS = [(1, 7, "1-7 days"), (8, 28, "8-28 days"), (29, 91, "29-91 days")]

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D").astype(float)
D = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                index_col="date").reindex(y.index)
dates = y.index
n = len(y)
yv = y.values

cal_cols = [c for c in D.columns if c.startswith(("yearly", "holiday", "around"))]
event_cols = [c for c in D.columns if c.startswith("event")]
hol_cols = [c for c in D.columns if c.startswith(("holiday", "around"))]
dow = dates.dayofweek.values
WD = pd.get_dummies(dates.dayofweek, prefix="wd", drop_first=True).astype(float)
WD.index = dates
is_event = D[event_cols].sum(axis=1).values > 0

origins = [i for i in range(n) if dates[i] >= FIRST_ORIGIN
           and (dates[i] - FIRST_ORIGIN).days % STEP == 0 and i + 7 <= n]
print(f"{len(origins)} forecast origins, {dates[origins[0]]:%d %b %Y} to "
      f"{dates[origins[-1]]:%d %b %Y}")

# ---------------------------------------------------------------------------
# 2. Forecasting functions: each takes the origin index o (first forecast
#    day) and returns arrays for days o .. o+H-1: mean, and 80%/95% bounds
#    where the model provides them.
# ---------------------------------------------------------------------------
def nb_bounds(mu, alpha):
    r = 1 / alpha
    p = r / (r + mu)
    return {f"lo{l}": stats.nbinom.ppf((1 - l / 100) / 2, r, p) for l in (80, 95)} | \
           {f"hi{l}": stats.nbinom.ppf(1 - (1 - l / 100) / 2, r, p) for l in (80, 95)}

def f_snaive(o, H):
    last = np.array([o - 1 - ((dow[o - 1] - dow[d]) % 7) for d in range(o, o + H)])
    return {"mean": yv[last]}

def f_snaive4(o, H):
    out = []
    for d in range(o, o + H):
        last = o - 1 - ((dow[o - 1] - dow[d]) % 7)
        out.append(yv[[last - 7 * k for k in range(4)]].mean())
    return {"mean": np.array(out)}

def f_ets(o, H):
    tr = y.iloc[max(0, o - WINDOW_TS):o] + 1
    m = ExponentialSmoothing(tr.values, trend=None, seasonal="mul", seasonal_periods=7,
                             initialization_method="estimated").fit()
    return {"mean": np.maximum(m.forecast(H) - 1, 0)}

def f_sarimax(o, H):
    s = max(0, o - WINDOW_TS)
    Xtr = D.iloc[s:o][cal_cols + event_cols]
    keep = Xtr.columns[Xtr.std() > 0]
    Xf = D.iloc[o:o + H][keep].copy()
    Xf[[c for c in keep if c in event_cols]] = 0.0       # events unknown ahead
    m = SARIMAX(np.log1p(yv[s:o]), exog=Xtr[keep].values, order=(1, 0, 1),
                seasonal_order=(0, 1, 1, 7)).fit(disp=0)
    fc = m.get_forecast(H, exog=Xf.values)
    mean, var = fc.predicted_mean, fc.var_pred_mean
    out = {"mean": np.maximum(np.exp(mean + var / 2) - 1, 0)}
    for l in (80, 95):
        z = stats.norm.ppf(1 - (1 - l / 100) / 2)
        out[f"lo{l}"] = np.maximum(np.exp(mean - z * np.sqrt(var)) - 1, 0)
        out[f"hi{l}"] = np.exp(mean + z * np.sqrt(var)) - 1
    return out

def f_nbmult(o, H):
    # a) multipliers from a recency-weighted NB regression on past data
    t = np.arange(o)
    df = max(4, int(round(o / 30.44 / 12)) + 3)
    B = dmatrix(f"bs(t, df={df}, degree=3, include_intercept=False) - 1",
                {"t": t}, return_type="dataframe")
    mult_cols = list(WD.columns) + cal_cols + event_cols
    Xm = pd.concat([WD.iloc[:o].reset_index(drop=True),
                    D.iloc[:o][cal_cols + event_cols].reset_index(drop=True)], axis=1)
    keep = [c for c in mult_cols if Xm[c].std() > 0]
    X = sm.add_constant(pd.concat([Xm[keep], B], axis=1))
    w = 0.5 ** ((o - 1 - t) / HALF_LIFE)
    pois = sm.GLM(yv[:o], X, family=sm.families.Poisson(), var_weights=w).fit()
    mu0 = pois.predict()
    alpha = max(1e-4, np.sum(w * ((yv[:o] - mu0) ** 2 - mu0) / mu0 ** 2) / w.sum())
    fit = sm.GLM(yv[:o], X, family=sm.families.NegativeBinomial(alpha=alpha),
                 var_weights=w).fit(start_params=pois.params)
    beta = fit.params[keep].values
    # calendar multipliers for the past (for the level) and the future
    Xall = pd.concat([WD.iloc[:o + H].reset_index(drop=True),
                      D.iloc[:o + H][cal_cols + event_cols].reset_index(drop=True)], axis=1)[keep]
    Xall.loc[o:, [c for c in keep if c in event_cols]] = 0.0
    mult = np.exp(Xall.values @ beta)
    # b) recent level from the last LEVEL_DAYS non-event days
    idx = [i for i in range(o - 1, -1, -1) if not is_event[i]][:LEVEL_DAYS]
    level = yv[idx].sum() / mult[idx].sum()
    mu = level * mult[o:o + H]
    return {"mean": mu, **nb_bounds(mu, alpha)}

# LightGBM: features for (origin o, target d)
csum = np.concatenate([[0], np.cumsum(yv)])
def trailing(o, k):
    return (csum[o] - csum[max(0, o - k)]) / min(k, o)
doy = dates.dayofyear.values
month = dates.month.values
HOL = D[hol_cols].values
EV = is_event.astype(float)
def lgb_features(o_arr, d_arr, event_known=True):
    o_arr, d_arr = np.asarray(o_arr), np.asarray(d_arr)
    last = o_arr - 1 - ((dow[o_arr - 1] - dow[d_arr]) % 7)
    sd4 = np.mean([yv[last - 7 * k] for k in range(4)], axis=0)
    F = np.column_stack([
        d_arr - o_arr + 1,
        [trailing(o, 7) for o in o_arr], [trailing(o, 28) for o in o_arr],
        [trailing(o, 91) for o in o_arr], [trailing(o, 365) for o in o_arr], sd4,
        dow[d_arr], np.sin(2 * np.pi * doy[d_arr] / 365.25),
        np.cos(2 * np.pi * doy[d_arr] / 365.25), month[d_arr],
        HOL[d_arr], EV[d_arr] if event_known else np.zeros(len(d_arr)),
    ])
    return F

rng = np.random.default_rng(42)
pairs_d = np.repeat(np.arange(400, n), 3)
pairs_o = pairs_d - rng.integers(0, HORIZON, size=len(pairs_d))
ok = pairs_o >= 366
pairs_d, pairs_o = pairs_d[ok], pairs_o[ok]
F_all = lgb_features(pairs_o, pairs_d)
LGB_PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=50, bagging_fraction=0.8, bagging_freq=1,
                  feature_fraction=0.8, verbose=-1, seed=1, num_threads=4)

def f_lgbm(o, H):
    tr = pairs_d < o                    # target must be before the origin
    m = lgb.train(LGB_PARAMS, lgb.Dataset(F_all[tr], yv[pairs_d[tr]]),
                  num_boost_round=400)
    d = np.arange(o, o + H)
    return {"mean": m.predict(lgb_features(np.full(H, o), d, event_known=False))}

MODELS = {"Seasonal naive": f_snaive, "Seasonal naive (4-week mean)": f_snaive4,
          "ETS (Holt-Winters)": f_ets, "SARIMAX (log)": f_sarimax,
          "NB multiplier (model E adapted)": f_nbmult, "LightGBM": f_lgbm}

# ---------------------------------------------------------------------------
# 3. Run the backtest
# ---------------------------------------------------------------------------
# The full backtest takes about 11 minutes. If its results are already
# saved, they are reused; run "python step18_forecast_backtest.py --rerun"
# to recompute them.
import os
RERUN = "--rerun" in sys.argv or not os.path.exists("data/forecast_backtest.csv")
rows, t0 = [], time.time()
for k, o in enumerate(origins if RERUN else []):
    H = min(HORIZON, n - o)
    for name, f in MODELS.items():
        out = f(o, H)
        for j in range(H):
            rows.append({"origin": dates[o], "date": dates[o + j], "horizon": j + 1,
                         "model": name, "observed": yv[o + j],
                         **{key: float(v[j]) for key, v in out.items()}})
    if k % 20 == 0:
        print(f"  origin {k + 1}/{len(origins)} ({dates[o]:%Y-%m}), "
              f"{time.time() - t0:.0f}s", flush=True)
if RERUN:
    bt = pd.DataFrame(rows)
    bt.to_csv("data/forecast_backtest.csv", index=False, float_format="%.3f")
    print(f"Backtest finished: {len(bt):,} forecasts in {time.time() - t0:.0f}s")
else:
    bt = pd.read_csv("data/forecast_backtest.csv", parse_dates=["origin", "date"])
    print(f"Loaded saved backtest: {len(bt):,} forecasts")

# ---------------------------------------------------------------------------
# 4. Accuracy by model and horizon
# ---------------------------------------------------------------------------
def acc(g):
    e = g["observed"] - g["mean"]
    return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                      "WAPE_%": e.abs().sum() / g["observed"].sum() * 100,
                      "Bias": e.mean(), "n": len(g)})
bt["bucket"] = pd.cut(bt["horizon"], [0, 7, 28, 91], labels=[b[2] for b in BUCKETS])
accuracy = bt.groupby(["model", "bucket"], observed=True).apply(acc).reset_index()
overall = bt.groupby("model").apply(acc).reset_index().assign(bucket="All horizons")
accuracy = pd.concat([accuracy, overall], ignore_index=True)
base = accuracy[accuracy["model"] == "Seasonal naive"].set_index("bucket")["MAE"]
accuracy["MAE vs seasonal naive"] = accuracy["MAE"] / accuracy["bucket"].map(base)
accuracy.to_csv("data/forecast_accuracy.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print("\nForecast accuracy (MAE, incidents per day):")
print(accuracy.pivot(index="model", columns="bucket", values="MAE")
      .sort_values("All horizons").round(3).to_string())
print("\nRMSE:")
print(accuracy.pivot(index="model", columns="bucket", values="RMSE")
      .sort_values("All horizons").round(3).to_string())

# Weekly and monthly totals (forecasts summed over each target week/month)
tot = []
for rule, lab in [("W", "weekly totals"), ("MS", "monthly totals")]:
    for name, g in bt[bt["horizon"] <= 91].groupby("model"):
        s = g.groupby(["origin", pd.Grouper(key="date", freq=rule)])[["observed", "mean"]].sum()
        cnt = g.groupby(["origin", pd.Grouper(key="date", freq=rule)]).size()
        s = s[cnt >= (7 if rule == "W" else 28)]
        tot.append({"model": name, "aggregate": lab,
                    "WAPE_%": (s["observed"] - s["mean"]).abs().sum() / s["observed"].sum() * 100})
tot = pd.DataFrame(tot).pivot(index="model", columns="aggregate", values="WAPE_%")
print("\nWAPE % on weekly and monthly totals:")
print(tot.round(1).to_string())
tot.to_csv("data/forecast_totals_accuracy.csv", float_format="%.3f")

# ---------------------------------------------------------------------------
# 5. Interval coverage (models that produce intervals)
# ---------------------------------------------------------------------------
cov = []
for name, g in bt.dropna(subset=["lo95"]).groupby("model"):
    for (a, b_, lab) in BUCKETS:
        gg = g[(g["horizon"] >= a) & (g["horizon"] <= b_)]
        for l in (80, 95):
            inside = (gg["observed"] >= gg[f"lo{l}"]) & (gg["observed"] <= gg[f"hi{l}"])
            cov.append({"model": name, "bucket": lab, "level": l,
                        "coverage": inside.mean(),
                        "mean_width": (gg[f"hi{l}"] - gg[f"lo{l}"]).mean()})
cov = pd.DataFrame(cov)
cov.to_csv("data/forecast_coverage.csv", index=False, float_format="%.4f")
print("\nInterval coverage:")
print(cov.pivot_table(index=["model", "level"], columns="bucket", values="coverage")
      .round(3).to_string())

# ---------------------------------------------------------------------------
# 6. Figure 25
# ---------------------------------------------------------------------------
order = accuracy[accuracy["bucket"] == "All horizons"].sort_values("MAE")["model"].tolist()

# Noise floor for the test period: the MAE that would remain if the best
# model's expected counts were exactly right, simulated from a negative
# binomial with model E's dispersion (alpha = 0.0166). Counts were lower in
# 2016-2026 than over the whole series, so this floor is lower than the
# 3.3 found in Steps 13-15.
_g = bt[bt["model"] == order[0]]
_r = 1 / 0.0166
_sim = stats.nbinom.rvs(_r, _r / (_r + _g["mean"].values[None, :]),
                        size=(50, len(_g)), random_state=np.random.default_rng(7))
FLOOR = np.abs(_sim - _g["mean"].values).mean()
print(f"Noise floor for the 2016-2026 test period: MAE {FLOOR:.2f}")
palette = {"Seasonal naive": "#d1d5db", "Seasonal naive (4-week mean)": "#9ca3af",
           "ETS (Holt-Winters)": "#93b4ef", "SARIMAX (log)": "#2a6fdb",
           "NB multiplier (model E adapted)": "#123a7a", "LightGBM": "#c2410c"}
fig = plt.figure(figsize=(14, 12))
gs = fig.add_gridspec(2, 2)

a = fig.add_subplot(gs[0, 0])                 # MAE by horizon bucket
labels = [b[2] for b in BUCKETS]
x = np.arange(len(labels))
w = 0.8 / len(order)
for i, name in enumerate(order):
    vals = [accuracy[(accuracy.model == name) & (accuracy.bucket == l)]["MAE"].iloc[0]
            for l in labels]
    a.bar(x + (i - len(order) / 2 + 0.5) * w, vals, width=w * 0.92,
          color=palette[name], label=name)
a.axhline(FLOOR, color="#111827", linestyle="--", linewidth=1)
a.text(2.45, FLOOR + 0.02, f"noise floor for 2016-2026 (about {FLOOR:.1f})",
       fontsize=8, ha="right", va="bottom")
a.set_xticks(x, ["1-7 days ahead", "8-28 days ahead", "29-91 days ahead"])
a.set_ylim(2.6, None)
a.set_ylabel("MAE (incidents per day)")
a.set_title("(a) Forecast error by horizon (lower = better)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper left")

a = fig.add_subplot(gs[0, 1])                 # MAE by individual horizon
for name in order:
    s = bt[bt.model == name].groupby("horizon").apply(
        lambda g: (g["observed"] - g["mean"]).abs().mean())
    a.plot(s.index, s.rolling(7, center=True, min_periods=1).mean(),
           color=palette[name], linewidth=2, label=name)
a.axhline(FLOOR, color="#111827", linestyle="--", linewidth=1)
a.set_xlabel("Days ahead")
a.set_ylabel("MAE (7-day smoothed)")
a.set_title("(b) Forecast error by days ahead", loc="left", fontsize=11)

a = fig.add_subplot(gs[1, 0])                 # coverage
cm = cov[cov.level == 95]
names_cov = [m for m in order if m in cm.model.unique()]
for i, name in enumerate(names_cov):
    vals = [cm[(cm.model == name) & (cm.bucket == l)]["coverage"].iloc[0] * 100 for l in labels]
    a.bar(x + (i - 0.5) * 0.36, vals, width=0.32, color=palette[name], label=name)
    for xi, v in zip(x + (i - 0.5) * 0.36, vals):
        a.text(xi, v + 0.4, f"{v:.1f}", ha="center", fontsize=8.5)
a.axhline(95, color="#111827", linestyle="--", linewidth=1)
a.set_xticks(x, ["1-7 days ahead", "8-28 days ahead", "29-91 days ahead"])
a.set_ylim(75, 101)
a.set_ylabel("Days inside the 95% interval (%)")
a.set_title("(c) 95% interval coverage (dashed = target)", loc="left", fontsize=11)
a.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=8.5,
         loc="lower right", framealpha=1)

a = fig.add_subplot(gs[1, 1])                 # example forecast
best = order[0]
ex_origin = bt["origin"].unique()[-6]
g = bt[(bt.model == best) & (bt.origin == ex_origin)]
if "lo95" in g and g["lo95"].notna().any():
    a.fill_between(g["date"], g["lo95"], g["hi95"], color="#dbe7fb", step="mid",
                   label="95% interval")
a.plot(g["date"], g["mean"], color=palette[best], linewidth=1.6, label=f"{best} forecast")
hist = y[ex_origin - pd.Timedelta(days=42):g["date"].max()]
a.scatter(hist.index, hist.values, s=10, color="#6b7280", zorder=3, label="Observed")
a.axvline(ex_origin, color="#111827", linestyle=":", linewidth=1)
a.text(ex_origin, a.get_ylim()[1] * 0.95, " forecast made", fontsize=8.5)
a.set_ylim(0, a.get_ylim()[1] * 1.3)
a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
a.set_ylabel("Incidents per day")
a.set_title(f"(d) Example: 91-day forecast from {pd.Timestamp(ex_origin):%d %b %Y}",
            loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=3)

for a in fig.axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig25_forecast_backtest.png", dpi=150)
print("Saved fig25_forecast_backtest.png")
