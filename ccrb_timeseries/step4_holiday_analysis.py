"""
Step 4 - Do NYC holidays (or the days around them) show unusual incident counts?

Run   : python step4_holiday_analysis.py            (actual holiday dates)
        python step4_holiday_analysis.py observed   (observed weekday dates)

Input : data/daily_incident_counts.csv   (output of step3_daily_scatter.py)
Output: data/nyc_holidays_2000_2026.csv   (holiday dates: actual and observed)
        data/expected_daily_counts.csv    (expected count for every day)
        data/holiday_effects[_observed].csv         (effect of each holiday)
        data/holiday_window_effects[_observed].csv  (effect, days -7 to +7)
        fig3_holiday_day_effect[_observed].png      (bar chart)
        fig4_holiday_window_heatmap[_observed].png  (heatmap)

Method
------
Daily counts change with the long-run trend, the season, and the day of
the week. To isolate a holiday effect, each day is compared with an
"expected" count: the MEDIAN of the same weekday 1, 2, 3 and 4 weeks
before and after (8 comparison days). Holiday and notable dates are left
out of these comparison days so one holiday cannot distort another's
baseline. The median, rather than the mean, keeps one extreme day (such as
30 May 2020) from distorting the baseline.

    % difference = (observed / expected - 1) x 100

For each holiday, the years are pooled:
    pooled % difference = sum(observed) / sum(expected) - 1
A 95% confidence interval comes from resampling years (bootstrap), and a
Wilcoxon signed-rank test checks whether observed - expected is centred on
zero. Because 18 holidays are tested at once, p-values are adjusted with
the Benjamini-Hochberg procedure (q-values); q < 0.05 is treated as a real
effect.
"""

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import holidays                          # public-holiday calendars
from scipy.stats import wilcoxon         # signed-rank test
from statsmodels.stats.multitest import multipletests   # Benjamini-Hochberg
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import sys

# DATE_MODE chooses which date represents a holiday that falls on a weekend:
#   "actual"   - the calendar date (e.g. Saturday 4 July)
#   "observed" - the weekday off (Saturday -> Friday before,
#                Sunday -> Monday after), as listed by the holidays package
# Only fixed-date holidays are affected: New Year's Day, Lincoln's Birthday,
# Juneteenth, Independence Day, Veterans Day and Christmas Day.
DATE_MODE = sys.argv[1] if len(sys.argv) > 1 else "actual"
assert DATE_MODE in ("actual", "observed")
SUFFIX = "" if DATE_MODE == "actual" else "_observed"

YEARS = range(2000, 2027)
WINDOW = 7                    # days before/after the holiday to examine
rng = np.random.default_rng(42)   # fixed seed so the bootstrap is repeatable

# ---------------------------------------------------------------------------
# 2. Load the daily series from Step 3
# ---------------------------------------------------------------------------
daily = pd.read_csv("data/daily_incident_counts.csv", parse_dates=["date"],
                    index_col="date")["incidents"]
first_day, last_day = daily.index.min(), daily.index.max()

# ---------------------------------------------------------------------------
# 3. Build the NYC holiday calendar
#    a) Official New York public holidays from the `holidays` package
#       (US federal holidays plus New York's Lincoln's Birthday).
#       - Entries marked "(observed)" are the weekday off when a holiday
#         falls on a weekend. Both dates are kept: "actual_date" and
#         "observed_date" (the same as actual_date in weekday years).
#         DATE_MODE picks which one is analysed.
#       - "Susan B. Anthony Day" is a NY commemoration, not a day off: dropped.
#       - Election Day is a NY public holiday in every year (there is a
#         general election each November), but the package lists it only
#         for some years, so it is computed directly: the Tuesday after
#         the first Monday in November.
#    b) Notable NYC dates that are not public holidays but are known for
#       large crowds or celebrations.
# ---------------------------------------------------------------------------
rows = []
observed_of = {}     # actual date -> observed weekday, for weekend holidays
# one extra year each side so e.g. New Year's Day 2005 (Saturday), observed
# on Friday 31 Dec 2004, is captured
ny = holidays.US(subdiv="NY", years=range(YEARS.start - 1, YEARS.stop + 1))
for date, name in ny.items():
    for part in name.split("; "):            # some dates carry two names
        if "(observed)" in part:
            obs = pd.Timestamp(date)
            # Friday observances belong to Saturday, Monday to Sunday
            actual = obs + pd.Timedelta(days=1 if obs.dayofweek == 4 else -1)
            observed_of[actual] = obs
            continue
        if part == "Susan B. Anthony Day":
            continue
        if part == "Election Day":
            continue                         # added for every year below
        part = part.replace(" National Independence Day", "")  # "Juneteenth"
        rows.append((pd.Timestamp(date), part, "NY public holiday"))

for y in YEARS:
    first_monday = pd.Timestamp(f"{y}-11-01") + pd.offsets.Week(weekday=0)
    rows.append((first_monday + pd.Timedelta(days=1), "Election Day",
                 "NY public holiday"))
    for md, name in [("12-31", "New Year's Eve"),
                     ("03-17", "St. Patrick's Day"),
                     ("10-31", "Halloween"),
                     ("12-24", "Christmas Eve")]:
        rows.append((pd.Timestamp(f"{y}-{md}"), name, "Notable NYC date"))

hol = (pd.DataFrame(rows, columns=["actual_date", "holiday", "type"])
         .drop_duplicates().sort_values("actual_date").reset_index(drop=True))
hol = hol[hol["actual_date"].dt.year.isin(YEARS)]
hol["observed_date"] = hol["actual_date"].map(observed_of).fillna(hol["actual_date"])
hol["falls_on_weekend"] = hol["actual_date"] != hol["observed_date"]
hol.to_csv("data/nyc_holidays_2000_2026.csv", index=False)

# The date analysed, per DATE_MODE; keep only dates inside the data
hol["date"] = hol[f"{DATE_MODE}_date"]
hol = hol[(hol["date"] >= first_day) & (hol["date"] <= last_day)]
print(f"Date mode: {DATE_MODE}")
print(f"Holiday/notable dates in the study period: {len(hol)} "
      f"({hol['falls_on_weekend'].sum()} moved by observance)")

# Every actual AND observed date is kept out of the baselines, in both
# modes, so the two versions are compared against identical expected counts
special_dates = pd.concat([hol["actual_date"], hol["observed_date"]]).unique()

# ---------------------------------------------------------------------------
# 4. Expected count for every day: median of the same weekday +/-1..4 weeks,
#    leaving out holiday/notable dates (actual and observed)
# ---------------------------------------------------------------------------
clean = daily.copy().astype(float)
clean[clean.index.isin(special_dates)] = np.nan   # exclude from baselines

neighbours = pd.concat(
    [clean.shift(7 * k) for k in (-4, -3, -2, -1, 1, 2, 3, 4)], axis=1)
expected = neighbours.median(axis=1, skipna=True)
expected[neighbours.notna().sum(axis=1) < 5] = np.nan   # need >= 5 days
pct_diff = (daily / expected - 1) * 100
expected.rename("expected").to_csv("data/expected_daily_counts.csv")

# Reference: how much ordinary days vary around their expected value
ordinary = pct_diff[~daily.index.isin(special_dates)].dropna()
print(f"Ordinary days: median % difference {ordinary.median():+.1f}%, "
      f"middle 50% between {ordinary.quantile(.25):+.1f}% and "
      f"{ordinary.quantile(.75):+.1f}%")

# ---------------------------------------------------------------------------
# 5. Effect on the holiday itself
# ---------------------------------------------------------------------------
def bootstrap_ci(obs, exp, n=5000):
    """95% CI for sum(obs)/sum(exp)-1, resampling years with replacement."""
    idx = rng.integers(0, len(obs), size=(n, len(obs)))
    ratios = obs[idx].sum(axis=1) / exp[idx].sum(axis=1) - 1
    return np.percentile(ratios, [2.5, 97.5]) * 100

results = []
for name, grp in hol.groupby("holiday"):
    d = grp["date"]
    obs = daily.reindex(d).to_numpy(float)
    exp = expected.reindex(d).to_numpy(float)
    ok = ~np.isnan(exp)
    obs, exp = obs[ok], exp[ok]
    lo, hi = bootstrap_ci(obs, exp)
    results.append({
        "holiday": name,
        "type": grp["type"].iloc[0],
        "years": int(ok.sum()),
        "mean_observed": obs.mean(),
        "mean_expected": exp.mean(),
        "pct_diff": (obs.sum() / exp.sum() - 1) * 100,
        "ci_low": lo, "ci_high": hi,
        "years_above_expected": int((obs > exp).sum()),
        "years_below_expected": int((obs < exp).sum()),
        # median of the yearly % differences: a check that the pooled
        # figure is not driven by one or two unusual years
        "median_year_pct": np.median((obs / exp - 1) * 100),
        "p_value": wilcoxon(obs - exp).pvalue,
    })

res = pd.DataFrame(results)
res["q_value"] = multipletests(res["p_value"], method="fdr_bh")[1]
res = res.sort_values("pct_diff").reset_index(drop=True)
res.round(3).to_csv(f"data/holiday_effects{SUFFIX}.csv", index=False)
pd.set_option("display.width", 160)
print(res.round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# 6. The period around each holiday: pooled % difference for each day from
#    7 days before (-7) to 7 days after (+7). Each window day is compared
#    with its own same-weekday baseline, so the weekday pattern is removed.
# ---------------------------------------------------------------------------
offsets = range(-WINDOW, WINDOW + 1)
# rows in the same top-to-bottom order as Figure 3
window = pd.DataFrame(index=res["holiday"][::-1], columns=list(offsets),
                      dtype=float)
for name, grp in hol.groupby("holiday"):
    for k in offsets:
        d = grp["date"] + pd.Timedelta(days=k)
        obs = daily.reindex(d).to_numpy(float)
        exp = expected.reindex(d).to_numpy(float)
        ok = ~np.isnan(exp) & ~np.isnan(obs)
        window.loc[name, k] = (obs[ok].sum() / exp[ok].sum() - 1) * 100
window.round(1).to_csv(f"data/holiday_window_effects{SUFFIX}.csv")

# ---------------------------------------------------------------------------
# 7. Figure 3 - effect on the day, with 95% confidence intervals
#    Holidays whose effect is statistically clear (q < 0.05) are dark;
#    others are light.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 7.5))
y = np.arange(len(res))
sig = res["q_value"] < 0.05
colors = np.where(sig, "#2a6fdb", "#a9c4f0")
ax.barh(y, res["pct_diff"], color=colors, height=0.65)
ax.errorbar(res["pct_diff"], y,
            xerr=[res["pct_diff"] - res["ci_low"], res["ci_high"] - res["pct_diff"]],
            fmt="none", ecolor="#374151", elinewidth=1, capsize=2)
ax.axvline(0, color="#111827", linewidth=1)
ax.set_yticks(y, [f"{h}  (n={n})" for h, n in zip(res["holiday"], res["years"])])
ax.set_xlabel("% difference from expected incidents on the day")
ax.set_title(f"Incidents on NYC holidays ({DATE_MODE} dates) vs. the same weekday "
             "in surrounding weeks\n2000-2026; bars = pooled % difference, lines = 95% CI; "
             "dark = significant (q < 0.05)", fontsize=11)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(f"fig3_holiday_day_effect{SUFFIX}.png", dpi=150)

# ---------------------------------------------------------------------------
# 8. Figure 4 - heatmap of the 15-day window around each holiday
#    Diverging colours: blue = fewer incidents than expected, red = more,
#    grey/white = about as expected. Colour scale is capped at +/-60%.
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 7.5))
cmap = mcolors.LinearSegmentedColormap.from_list(
    "div", ["#1d4ed8", "#93b4ef", "#f3f4f6", "#f2a38a", "#b91c1c"])
norm = mcolors.TwoSlopeNorm(vmin=-60, vcenter=0, vmax=60)
im = ax.imshow(window.to_numpy(float), cmap=cmap, norm=norm, aspect="auto")
for i in range(window.shape[0]):
    for j in range(window.shape[1]):
        v = window.iat[i, j]
        ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=7.5,
                color="white" if abs(v) > 40 else "#111827")
ax.set_xticks(range(len(offsets)), [f"{k:+d}" if k else "Day" for k in offsets])
ax.set_yticks(range(len(window)), window.index)
ax.set_xlabel("Days relative to the holiday")
ax.set_title("% difference from expected incidents, 7 days before to 7 days "
             f"after each NYC holiday ({DATE_MODE} dates, 2000-2026)", fontsize=11)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("% difference from expected")
fig.tight_layout()
fig.savefig(f"fig4_holiday_window_heatmap{SUFFIX}.png", dpi=150)
print(f"Saved fig3_holiday_day_effect{SUFFIX}.png and "
      f"fig4_holiday_window_heatmap{SUFFIX}.png")

# ---------------------------------------------------------------------------
# 9. Side check (uses Incident Hour once, only as a diagnostic):
#    Is Jan 1 a placeholder date for unknown dates? If it were, its
#    incidents would not cluster at any particular time. Instead they
#    cluster just after midnight, i.e. New Year's Eve celebrations
#    recorded on the new date.
# ---------------------------------------------------------------------------
inc = pd.read_csv("data/ccrb_complaints_2000_onward.csv")
inc["date"] = pd.to_datetime(inc["Incident Date"], format="%m/%d/%Y")
early = inc["Incident Hour"] <= 3                      # 12 am to 3:59 am
for name in ["New Year's Day", "Independence Day", "Labor Day"]:
    on_day = inc["date"].isin(hol.loc[hol["holiday"] == name, "date"])
    print(f"{name}: {early[on_day].mean():.0%} of incidents between "
          f"12 am and 4 am (all days: {early.mean():.0%})")
plt.show()
