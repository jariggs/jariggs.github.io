"""
Step 8: Final model plotted over the raw data, extrapolated to October 2027.

Model (recommended in Step 7):
  - Random walk with drift plus two intervention terms for the 2021-2022 surge
      surge_ramp  : level rises linearly Nov 2021 - Feb 2022, then stays shifted
      oct2021_dip : one-month additive outlier in Oct 2021
  - Prediction intervals by bootstrap, resampling the most recent 36 residuals
    (plus resampling of the drift estimate for parameter uncertainty)

Plot
  - Scatter: raw monthly index values
  - Solid line: model's one-step-ahead fitted values over the observed period
  - Dashed line: model forecast, Nov 2026 - Oct 2027, with 80% and 95% bands
  - Shaded, labelled outlier periods with notes on what was happening at the time
"""

# --- 1. Import libraries ------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import statsmodels.api as sm
import textwrap

RNG = np.random.default_rng(2027)       # fixed seed for reproducible bootstrap intervals
B = 10000                               # bootstrap paths (more than Step 7 for smoother bands)

# --- 2. Load the data ---------------------------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")
y = df["ppi"]
dy = y.diff().dropna()

# --- 3. Intervention terms (level form, then differenced) ---------------------
ramp = pd.Series(0.0, index=y.index)
ramp.loc["2021-11-01":"2022-02-01"] = [0.25, 0.50, 0.75, 1.00]
ramp.loc["2022-03-01":] = 1.0
dip = pd.Series(0.0, index=y.index)
dip.loc["2021-10-01"] = 1.0
X = sm.add_constant(pd.DataFrame({"surge_ramp": ramp.diff(), "oct2021_dip": dip.diff()}).dropna())

# --- 4. Fit: random walk with drift + interventions (OLS on monthly changes) --
fit = sm.OLS(dy, X).fit()
mu, se_mu = fit.params["const"], fit.bse["const"]
resid = fit.resid
print(fit.summary().tables[1])
print(f"Drift = {mu:.4f} points/month ({mu * 12 / y.iloc[-1] * 100:.2f}% a year at the current level)")

# One-step-ahead fitted values: last month's value + drift + intervention effects
fitted = y.shift(1) + fit.fittedvalues
fitted = fitted.dropna()

# --- 5. Forecast to Oct 2027 with bootstrap intervals -------------------------
end = pd.Timestamp("2027-10-01")
future = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(1), end, freq="MS")
h = len(future)
point = y.iloc[-1] + mu * np.arange(1, h + 1)      # interventions are already in the level

pool = resid.values[-36:] - resid.values[-36:].mean()          # recent 36 residuals, centred
mu_b = mu + RNG.choice(resid.values - resid.values.mean(), size=(B, len(resid))).mean(axis=1)
paths = y.iloc[-1] + np.cumsum(RNG.choice(pool, size=(B, h)) + mu_b[:, None], axis=1)
lo95, lo80, hi80, hi95 = np.percentile(paths, [2.5, 10, 90, 97.5], axis=0)

fc = pd.DataFrame({"forecast": point, "lo80": lo80, "hi80": hi80, "lo95": lo95, "hi95": hi95},
                  index=future)
print("\nForecast, Nov 2026 - Oct 2027")
print(fc.round(2).to_string())

# --- 6. Outlier periods and context notes -------------------------------------
# Notes describe what coincided with each period; BLS does not publish a cause for
# individual index moves, so these are context, not confirmed explanations.
events = [
    dict(start="2000-09-15", end="2000-10-15", label="A", color="#e76f51",
         title="Oct 2000: +3.4 pts (+3.1%)",
         note="Peak of the 2000 advertising boom: U.S. ad spending\n"
              "grew about 13%, the most in 16 years, driven by dot-com\n"
              "advertisers, the presidential election and the Sydney\n"
              "Olympics (Sept 2000). The boom ended in 2001."),
    dict(start="2019-12-15", end="2020-01-15", label="B", color="#2a9d8f",
         title="Jan 2020: -2.3 pts (-1.6%)",
         note="BLS listed advertising agency services among January\n"
              "2020 price declines without giving a cause. January is\n"
              "when many agency fees are reset. It came before COVID-19;\n"
              "the index kept falling to mid-2020 as the pandemic cut\n"
              "advertising budgets."),
    dict(start="2021-09-15", end="2022-02-15", label="C", color="#6a4c93",
         title="Oct 2021 - Feb 2022: -3.4 then +13.0 pts",
         note="BLS reorganised the industry's product indexes (a new\n"
              "advertising agency services index, Sep 2021 = 100; older\n"
              "sub-indexes ended in 2021). This coincided with a record\n"
              "rebound in ad spending (about +22% in 2021) and economy-wide\n"
              "inflation. Model treats it as a one-off shift of\n"
              f"{fit.params['surge_ramp']:.1f} pts plus an Oct 2021 dip."),
]

# --- 7. Plot ------------------------------------------------------------------
fig = plt.figure(figsize=(13, 13))
gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.42, 1], hspace=0.30)
ax = fig.add_subplot(gs[0])
axn = fig.add_subplot(gs[1])          # row of explanation boxes
ax2 = fig.add_subplot(gs[2])

def draw(ax, start, zoom):
    obs = y.loc[start:]
    fit_s = fitted.loc[start:]
    for ev in events:
        ax.axvspan(pd.Timestamp(ev["start"]), pd.Timestamp(ev["end"]), color=ev["color"], alpha=0.18, lw=0)
    ax.fill_between(fc.index, fc.lo95, fc.hi95, color="#2a6f97", alpha=0.15, lw=0, label="95% interval (bootstrap)")
    ax.fill_between(fc.index, fc.lo80, fc.hi80, color="#2a6f97", alpha=0.30, lw=0, label="80% interval (bootstrap)")
    ax.scatter(obs.index, obs, s=14 if zoom else 9, color="black", alpha=0.75, zorder=3, label="Actual (monthly)")
    ax.plot(fit_s.index, fit_s, color="#2a6f97", linewidth=1.1, label="Model: one-step fitted values")
    # join the last fitted point to the forecast so the dashed line starts at the last actual
    ax.plot([y.index[-1], *fc.index], [y.iloc[-1], *fc.forecast], color="#2a6f97",
            linewidth=2, linestyle="--", label="Model: forecast to Oct 2027")
    ax.axvline(y.index[-1], color="0.5", linestyle=":", linewidth=1)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Index (Jun 1995 = 100)")

# Top panel: full history with lettered outlier markers
draw(ax, "1995-06-01", zoom=False)
ax.set_title("PPI: Advertising Agencies, actual values and final model "
             "(random walk with drift + surge terms, bootstrap intervals)", fontsize=12)
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(pd.Timestamp("1995-01-01"), pd.Timestamp("2028-03-01"))
label_y = {"A": 121, "B": 147, "C": 128}
for ev in events:
    mid = pd.Timestamp(ev["start"]) + (pd.Timestamp(ev["end"]) - pd.Timestamp(ev["start"])) / 2
    ax.annotate(ev["label"], xy=(mid, label_y[ev["label"]]), ha="center", fontsize=12, fontweight="bold",
                color=ev["color"],
                bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=ev["color"]))
# Explanation boxes in their own row, one per outlier period
axn.axis("off")
for i, ev in enumerate(events):
    body = textwrap.fill(ev["note"].replace("\n", " ").replace("economy- wide", "economy-wide"), 52)
    axn.text(0.005 + i * 0.335, 0.97, f"{ev['label']}   {ev['title']}\n\n{body}",
             transform=axn.transAxes, va="top", ha="left", fontsize=8.6,
             bbox=dict(boxstyle="round,pad=0.6", fc="white", ec=ev["color"], lw=1.4))
axn.text(0.0, -0.20, "Notes describe what coincided with each period. BLS does not publish causes for "
         "individual index movements, so these are context rather than confirmed explanations.",
         transform=axn.transAxes, fontsize=8, style="italic", color="0.35")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

# Bottom panel: zoom on 2019 onward, where outliers B and C and the forecast sit
draw(ax2, "2019-01-01", zoom=True)
ax2.set_title("Detail, 2019 - Oct 2027: solid = fitted to data, dashed = forecast", fontsize=11)
ax2.xaxis.set_major_locator(mdates.YearLocator(1))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax2.set_xlim(pd.Timestamp("2018-11-01"), pd.Timestamp("2027-12-01"))
ax2.annotate("B", xy=(pd.Timestamp("2020-01-01"), y.loc["2020-01-01"]), xytext=(-25, -30),
             textcoords="offset points", fontsize=11, fontweight="bold", color=events[1]["color"],
             arrowprops=dict(arrowstyle="-", color=events[1]["color"]))
ax2.annotate("C", xy=(pd.Timestamp("2021-10-01"), y.loc["2021-10-01"]), xytext=(-30, -5),
             textcoords="offset points", fontsize=11, fontweight="bold", color=events[2]["color"],
             arrowprops=dict(arrowstyle="-", color=events[2]["color"]))
last = fc.iloc[-1]
ax2.annotate(f"Oct 2027 forecast: {last.forecast:.1f}\n80%: {last.lo80:.1f} - {last.hi80:.1f}\n"
             f"95%: {last.lo95:.1f} - {last.hi95:.1f}",
             xy=(fc.index[-1], last.forecast), xytext=(-175, -70), textcoords="offset points",
             fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="#2a6f97"),
             arrowprops=dict(arrowstyle="->", color="#2a6f97"))
ax2.text(pd.Timestamp("2023-01-01"), 140.5,
         f"Drift = {mu:.3f} pts/month (about {mu * 12 / y.iloc[-1] * 100:.2f}% a year)\n"
         f"Surge shift = {fit.params['surge_ramp']:.2f} pts; Oct 2021 dip = {fit.params['oct2021_dip']:.2f} pts",
         fontsize=9, bbox=dict(boxstyle="round", fc="#f7f7f7", ec="0.7"))

fig.savefig("figures/fig20_final_model.png", dpi=200, bbox_inches="tight")
plt.show()
