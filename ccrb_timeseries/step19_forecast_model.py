"""
Step 19 - The recommended forecasting model: fit, equations, plot, and a
forecast for 31 December 2026.

Recommended model (Step 18): "NB multiplier" - model E adapted for
forecasting. Best at every horizon (1-7, 8-28, 29-91 days) on MAE, RMSE
and weekly/monthly totals, with well-calibrated intervals.

Input : data/daily_series_model.csv  (Step 8: ends 31 Aug 2026)
        data/count_model_design.csv  (Step 12: calendar and event columns)
        data/forecast_backtest.csv   (Step 18: past forecasts)
        data/daily_incident_counts.csv (Step 3: includes the incomplete
                                         Sep-Oct 2026 counts, shown only)
Output: data/forecast_model_multipliers.csv  (fitted calendar multipliers)
        data/forecast_sep_dec_2026.csv       (daily forecast, 1 Sep-31 Dec 2026)
        fig26_forecast_model_equation.png
        fig27_forecast_model_fit.png

Model
  Stage 1 (calendar multipliers): negative binomial (NB2) regression on all
  past days, weighted by recency (half-life 3 years):
    log mu_t = b0 + sum_j theta_j B_j(t)               past level (spline)
             + sum_d delta_d D_d(t)                     weekday
             + sum_k [a_k sin(2 pi k tau_t/365.25) + b_k cos(...)]   yearly
             + sum_h eta_h H_h(t) + sum_r lambda_r A_r(t)   holidays
             + sum_e omega_e E_e(t)                     past events
  Calendar multiplier for any day (events set to 0 for future days):
    m_t = exp(delta_d(t) + yearly_t + eta_h(t) + lambda_r(t))
  Stage 2 (recent level): L_T = sum y_t / sum m_t over the last 56
  non-event days before the forecast origin T.
  Forecast: yhat_{T+h} = L_T * m_{T+h};  Y_{T+h} ~ NegBin(yhat, alpha).
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")
BLUE, ORANGE, GREY, DARK = "#2a6fdb", "#c2410c", "#6b7280", "#123a7a"
LEVEL_DAYS, HALF_LIFE = 56, 3 * 365
TARGET = pd.Timestamp("2026-12-31")

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D").astype(float)
D = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                index_col="date").reindex(y.index)
n = len(y)
T = y.index[-1] + pd.Timedelta(days=1)                 # forecast origin: 1 Sep 2026
future = pd.date_range(T, TARGET)
print(f"Fitted on {y.index[0]:%d %b %Y}-{y.index[-1]:%d %b %Y} ({n:,} days); "
      f"forecasting {len(future)} days to {TARGET:%d %b %Y}")

# ---------------------------------------------------------------------------
# 2. Calendar terms for past and future days
#    Weekday dummies (Monday = reference), Fourier terms (K = 3), holiday
#    and around-holiday indicators (actual dates, Step 6 rules), events.
# ---------------------------------------------------------------------------
import holidays
all_days = y.index.append(future)

def calendar(days):
    C = pd.DataFrame(index=days)
    for i, d in enumerate(["Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], start=1):
        C[f"weekday: {d}"] = (days.dayofweek == i).astype(float)
    ang = 2 * np.pi * (days.dayofyear - 1) / 365.25
    for k in range(1, 4):
        C[f"yearly sin{k}"] = np.sin(k * ang)
        C[f"yearly cos{k}"] = np.cos(k * ang)
    return C

C = calendar(all_days)
hol_cols = [c for c in D.columns if c.startswith(("holiday", "around"))]
event_cols = [c for c in D.columns if c.startswith("event")]

# Future holiday indicators: same rules as Steps 6 and 12, actual dates
ny = holidays.US(subdiv="NY", years=[2026])
names = {"Labor Day": "holiday: Labor Day", "Columbus Day": "holiday: Columbus Day",
         "Veterans Day": "holiday: Veterans Day",
         "Thanksgiving Day": "holiday: Thanksgiving Day",
         "Christmas Day": "holiday: Christmas Day"}
Hf = pd.DataFrame(0.0, index=future, columns=hol_cols + event_cols)
for d, nm in ny.items():
    d = pd.Timestamp(d)
    for part in nm.split("; "):
        if part in names and d in Hf.index:
            Hf.loc[d, names[part]] = 1.0
first_mon_nov = pd.Timestamp("2026-11-01") + pd.offsets.Week(weekday=0)
Hf.loc[first_mon_nov + pd.Timedelta(days=1), "holiday: Election Day"] = 1.0
for md, col in [("10-31", "holiday: Halloween"), ("12-24", "holiday: Christmas Eve"),
                ("12-31", "holiday: New Year's Eve")]:
    Hf.loc[pd.Timestamp(f"2026-{md}"), col] = 1.0
thanks = Hf.index[Hf["holiday: Thanksgiving Day"] == 1][0]
Hf.loc[thanks - pd.Timedelta(days=1), "around: day before Thanksgiving"] = 1.0
Hf.loc[thanks + pd.Timedelta(days=1), "around: day after Thanksgiving"] = 1.0
Hf.loc[pd.date_range("2026-12-26", "2026-12-30"), "around: 26-30 December"] = 1.0
H = pd.concat([D[hol_cols + event_cols], Hf])        # events are 0 in the future
print("Holiday/notable days in the forecast window:",
      ", ".join(f"{d:%d %b} {c.split(': ')[1]}" for d, r in Hf.iterrows()
                for c in hol_cols if r[c] == 1 and not c.startswith("around")))

# ---------------------------------------------------------------------------
# 3. Stage 1: recency-weighted negative binomial regression on past data
# ---------------------------------------------------------------------------
t = np.arange(n)
df = int(round(n / 30.44 / 12)) + 3
B = dmatrix(f"bs(t, df={df}, degree=3, include_intercept=False) - 1",
            {"t": t}, return_type="dataframe")
B.index = y.index
B.columns = [f"level spline {i + 1}" for i in range(B.shape[1])]
mult_cols = list(C.columns) + hol_cols + event_cols
X = sm.add_constant(pd.concat([C.loc[y.index], H.loc[y.index], B], axis=1))
w = 0.5 ** ((n - 1 - t) / HALF_LIFE)                  # recency weights
pois = sm.GLM(y.values, X, family=sm.families.Poisson(), var_weights=w).fit()
mu0 = pois.predict()
alpha = np.sum(w * ((y.values - mu0) ** 2 - mu0) / mu0 ** 2) / w.sum()  # moment estimate
fit = sm.GLM(y.values, X, family=sm.families.NegativeBinomial(alpha=alpha),
             var_weights=w).fit(start_params=pois.params)
beta = fit.params[mult_cols]
print(f"alpha = {alpha:.4f}")

# Calendar multipliers (events excluded: they are 0 in the future and are
# left out of the level calculation below)
cal_cols = list(C.columns) + hol_cols
Xall = pd.concat([C, H[hol_cols]], axis=1)[cal_cols]
m = pd.Series(np.exp(Xall.values @ beta[cal_cols].values), index=all_days)
pd.DataFrame({"coefficient": beta, "multiplier": np.exp(beta)}).to_csv(
    "data/forecast_model_multipliers.csv", float_format="%.5f")

# ---------------------------------------------------------------------------
# 4. Stage 2: recent level and the forecast
# ---------------------------------------------------------------------------
is_event = D[event_cols].sum(axis=1) > 0
recent = [d for d in y.index[::-1] if not is_event[d]][:LEVEL_DAYS]
L = y[recent].sum() / m[recent].sum()
yhat = L * m[future]
r = 1 / alpha
fc = pd.DataFrame({"forecast": yhat}, index=future)
for lvl in (80, 95):
    q = (1 - lvl / 100) / 2
    fc[f"lo{lvl}"] = stats.nbinom.ppf(q, r, r / (r + yhat))
    fc[f"hi{lvl}"] = stats.nbinom.ppf(1 - q, r, r / (r + yhat))

# Wider interval that also allows for the level drifting before the target
# date: the level is multiplied by ratios observed in the Step 18 backtest
# (actual / forecast totals, 61-91 days ahead), then NB noise is added.
bt = pd.read_csv("data/forecast_backtest.csv")
g = bt[(bt["model"] == "NB multiplier (model E adapted)") & (bt["horizon"] >= 61)]
ratios = g.groupby("origin").apply(lambda d: d["observed"].sum() / d["mean"].sum()).values
rng = np.random.default_rng(2026)
sims = []
for d in future:
    lev = rng.choice(ratios, 20000) * yhat[d]
    sims.append(stats.nbinom.rvs(r, r / (r + lev), random_state=rng))
sims = np.array(sims)
for lvl in (80, 95):
    q = (1 - lvl / 100) / 2
    fc[f"lo{lvl}_level"] = np.quantile(sims, q, axis=1)
    fc[f"hi{lvl}_level"] = np.quantile(sims, 1 - q, axis=1)
fc.to_csv("data/forecast_sep_dec_2026.csv", float_format="%.2f")

# Breakdown for 31 December 2026
row = Xall.loc[TARGET]
parts = {"Recent level (regular Monday, average time of year)": L}
for lab, cols in [("Weekday (Thursday)", ["weekday: Thu"]),
                  ("Time of year (31 December)", [c for c in cal_cols if c.startswith("yearly")]),
                  ("New Year's Eve", ["holiday: New Year's Eve"])]:
    parts[lab] = float(np.exp((row[cols] * beta[cols]).sum()))
f = fc.loc[TARGET]
print(f"\nForecast for {TARGET:%A %d %B %Y}:")
for k, v in parts.items():
    print(f"  {k:52s} {v:6.3f}")
print(f"  Expected count = {' x '.join(f'{v:.3f}' for v in parts.values())} = {f['forecast']:.2f}")
print(f"  80% interval {f['lo80']:.0f}-{f['hi80']:.0f}, 95% interval {f['lo95']:.0f}-{f['hi95']:.0f}")
print(f"  allowing for level drift: 80% {f['lo80_level']:.0f}-{f['hi80_level']:.0f}, "
      f"95% {f['lo95_level']:.0f}-{f['hi95_level']:.0f}")
print(f"Forecast average Sep-Dec 2026: {fc['forecast'].mean():.2f} per day; "
      f"December total {fc.loc['2026-12', 'forecast'].sum():.0f}")
print(f"Recent level L = {L:.2f}; last 56 days observed mean {y[recent].mean():.2f}")
pd.Series(parts).to_csv("data/forecast_2026_12_31_breakdown.csv", header=["factor"])

# ---------------------------------------------------------------------------
# 5. Figure 26 - equations
# ---------------------------------------------------------------------------
rows = [
    (r"$\mathbf{Stage\ 1:\ calendar\ multipliers}$ (fitted on past days, weighted by recency)", "", 14),
    (r"$\log\mu_t = \beta_0 + \sum_{j}\theta_j B_j(t) + \sum_{d=\mathrm{Tue}}^{\mathrm{Sun}}\delta_d D_d(t)"
     r"+ \sum_{k=1}^{3}\left[a_k\sin\frac{2\pi k\tau_t}{365.25} + b_k\cos\frac{2\pi k\tau_t}{365.25}\right]$",
     "past level + weekday + yearly cycle", 15),
    (r"$\qquad\quad + \sum_{h=1}^{17}\eta_h H_h(t) + \sum_{r=1}^{4}\lambda_r A_r(t) + \sum_{e=1}^{3}\omega_e E_e(t),"
     r"\qquad w_t = 0.5^{(T-1-t)/1095}$", "holidays + events; recency weights", 15),
    (r"$m_t = \exp\left(\delta_{d(t)} + \sum_{k}\left[a_k\sin\frac{2\pi k\tau_t}{365.25} + b_k\cos\frac{2\pi k\tau_t}{365.25}\right]"
     r" + \sum_h \eta_h H_h(t) + \sum_r \lambda_r A_r(t)\right)$", "calendar multiplier for day t", 15),
    (r"$\mathbf{Stage\ 2:\ recent\ level}$", "", 14),
    (r"$L_T = \left(\sum_{t\in W_T} y_t\right)\ /\ \left(\sum_{t\in W_T} m_t\right)$",
     "W_T = last 56 non-event days before T", 15),
    (r"$\mathbf{Forecast}$", "", 14),
    (r"$\hat{y}_{T+h} = L_T \cdot m_{T+h}, \qquad Y_{T+h} \sim \mathrm{NegBin}(\hat{y}_{T+h},\ \alpha),"
     r"\qquad \mathrm{Var} = \hat{y} + \alpha\,\hat{y}^2$", "h = 1, 2, ... days ahead", 15),
    (rf"$\hat\alpha = {alpha:.4f}$,  $L_T = {L:.2f}$ (origin $T$ = 1 Sep 2026; fitted on 1 Jan 2000 - 31 Aug 2026)",
     "", 13),
]
fig = plt.figure(figsize=(14, 7.0))
yv = 0.97
for text, label, size in rows:
    fig.text(0.02, yv, text, fontsize=size, va="top")
    if label:
        fig.text(0.98, yv, label, fontsize=11, va="top", ha="right", color="#4b5563",
                 style="italic")
    yv -= (0.075 if size == 14 else (0.12 if ("frac" in text or "sum" in text) else 0.085)) * 7.8 / 7.0
fig.savefig("fig26_forecast_model_equation.png", dpi=170)

# ---------------------------------------------------------------------------
# 6. Figure 27 - the model as a line with the raw data
#    (a) 2016-2026: raw daily counts; the model's out-of-sample forecasts
#        from the Step 18 backtest (for each day, the forecast made at the
#        most recent origin, 1-28 days earlier), as a 7-day average; and the
#        new forecast to 31 Dec 2026 with its 95% interval.
#    (b) Close-up July-December 2026, daily.
# ---------------------------------------------------------------------------
full = pd.read_csv("data/daily_incident_counts.csv", parse_dates=["date"],
                   index_col="date")["incidents"]
incomplete = full["2026-09-01":]
gb = bt[(bt["model"] == "NB multiplier (model E adapted)") & (bt["horizon"] <= 28)].copy()
gb["date"] = pd.to_datetime(gb["date"])
past_fc = gb.set_index("date")["mean"].sort_index()
past_fc = past_fc[~past_fc.index.duplicated(keep="last")]

fig, ax = plt.subplots(2, 1, figsize=(14, 11), gridspec_kw={"height_ratios": [1, 1]})
a = ax[0]
win = y["2016-01-01":]
a.scatter(win.index, win, s=4, color=GREY, alpha=0.45, linewidths=0,
          label="Observed (daily)", zorder=3)
a.scatter(incomplete.index, incomplete, s=8, facecolors="none", edgecolors=ORANGE,
          linewidths=0.6, label="Recorded so far, Sep-Oct 2026 (incomplete)", zorder=3)
a.plot(past_fc.rolling(7, center=True, min_periods=4).mean(), color=DARK,
       linewidth=1.3, label="Model forecasts, 1-28 days ahead (7-day average)", zorder=2)
a.fill_between(fc.index, fc["lo95"], fc["hi95"], color="#dbe7fb", step="mid", zorder=1,
               label="95% interval, new forecast")
a.plot(fc["forecast"].rolling(7, center=True, min_periods=4).mean(), color=BLUE,
       linewidth=2, label="New forecast to 31 Dec 2026 (7-day average)", zorder=2)
a.set_ylim(0, 40)
a.set_xlim(pd.Timestamp("2016-01-01"), TARGET + pd.Timedelta(days=20))
a.xaxis.set_major_locator(mdates.YearLocator(1))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.set_ylabel("Incidents per day")
a.set_title("(a) Recommended forecasting model and raw data, 2016-2026 "
            "(y-axis capped at 40)", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2, markerscale=2)

a = ax[1]
w2 = y["2026-07-01":]
a.fill_between(fc.index, fc["lo95_level"], fc["hi95_level"], color="#eef3fc", step="mid",
               label="95% interval incl. level drift")
a.fill_between(fc.index, fc["lo95"], fc["hi95"], color="#c9daf7", step="mid",
               label="95% interval")
a.fill_between(fc.index, fc["lo80"], fc["hi80"], color="#9dbbf0", step="mid",
               label="80% interval")
a.plot(fc.index, fc["forecast"], color=DARK, linewidth=1.5, label="Forecast (expected count)")
a.scatter(w2.index, w2, s=14, color=GREY, zorder=3, label="Observed")
a.scatter(incomplete.index, incomplete, s=14, facecolors="none", edgecolors=ORANGE,
          zorder=3, label="Recorded so far (incomplete)")
a.axvline(T, color="#111827", linestyle=":", linewidth=1)
a.text(T, 1, " forecast starts 1 Sep 2026", fontsize=8.5)
for d, lab in [("2026-09-07", "Labor Day"), ("2026-11-26", "Thanksgiving"),
               ("2026-12-25", "25 Dec"), ("2026-12-31", "31 Dec")]:
    d = pd.Timestamp(d)
    a.annotate(lab, (d, fc.loc[d, "forecast"]),
               xytext=(0, 34 if fc.loc[d, "forecast"] > 9 else -30),
               textcoords="offset points", ha="center", fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color="#9ca3af", linewidth=0.8))
a.scatter([TARGET], [f["forecast"]], s=60, color=ORANGE, zorder=5)
a.set_ylim(0, None)
a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
a.set_ylabel("Incidents per day")
a.set_title(f"(b) Daily forecast, 1 Sep - 31 Dec 2026; 31 Dec: expected {f['forecast']:.1f}, "
            f"95% interval {f['lo95']:.0f}-{f['hi95']:.0f}", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=4)
for a in ax:
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.spines[["top", "right"]].set_visible(False)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig27_forecast_model_fit.png", dpi=150)
print("Saved fig26_forecast_model_equation.png and fig27_forecast_model_fit.png")
