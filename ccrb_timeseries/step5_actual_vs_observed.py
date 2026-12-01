"""
Step 5 - Actual holiday date vs. the weekday it is observed on.

When a fixed-date holiday falls on a Saturday it is observed on the Friday
before; on a Sunday, the Monday after. This affects six holidays: New Year's
Day, Lincoln's Birthday, Juneteenth, Independence Day, Veterans Day and
Christmas Day.

Step 4 was run twice:
    python step4_holiday_analysis.py            -> data/holiday_effects.csv
    python step4_holiday_analysis.py observed   -> data/holiday_effects_observed.csv
Both runs use identical expected counts (every actual and observed date is
excluded from the baselines), so any difference comes only from which date
is analysed.

This script:
  A. compares the all-years results from the two runs, and
  B. looks ONLY at years when the holiday fell on a weekend - the only years
     where the two dates differ - and measures the % difference from
     expected on the actual (weekend) date and on the observed (weekday)
     date side by side.

Input : data/daily_incident_counts.csv, data/expected_daily_counts.csv,
        data/nyc_holidays_2000_2026.csv, data/holiday_effects*.csv
Output: data/actual_vs_observed_all_years.csv
        data/actual_vs_observed_weekend_years.csv
        data/actual_vs_observed_weekend_detail.csv
        fig5_actual_vs_observed.png
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt

AFFECTED = ["New Year's Day", "Lincoln's Birthday", "Juneteenth",
            "Independence Day", "Veterans Day", "Christmas Day"]

# ---------------------------------------------------------------------------
# 1. Load inputs produced by Steps 3 and 4
# ---------------------------------------------------------------------------
daily = pd.read_csv("data/daily_incident_counts.csv", parse_dates=["date"],
                    index_col="date")["incidents"]
expected = pd.read_csv("data/expected_daily_counts.csv", parse_dates=["date"],
                       index_col="date")["expected"]
hol = pd.read_csv("data/nyc_holidays_2000_2026.csv",
                  parse_dates=["actual_date", "observed_date"])

# ---------------------------------------------------------------------------
# A. All years: the two Step 4 runs side by side
# ---------------------------------------------------------------------------
cols = ["holiday", "years", "pct_diff", "ci_low", "ci_high", "q_value"]
a = pd.read_csv("data/holiday_effects.csv")[cols]
o = pd.read_csv("data/holiday_effects_observed.csv")[cols]
both = a.merge(o, on="holiday", suffixes=("_actual", "_observed"))
both = both[both["holiday"].isin(AFFECTED)]
both.round(3).to_csv("data/actual_vs_observed_all_years.csv", index=False)
print("A. All years (pooled % difference from expected)")
print(both.round(1).to_string(index=False))

# ---------------------------------------------------------------------------
# B. Weekend years only
#    For each weekend holiday-year, record observed and expected counts on
#    the actual weekend date and on the observed weekday.
# ---------------------------------------------------------------------------
wk = hol[hol["falls_on_weekend"] & hol["holiday"].isin(AFFECTED)].copy()
for which in ("actual", "observed"):
    d = wk[f"{which}_date"]
    wk[f"obs_{which}"] = daily.reindex(d).to_numpy(float)
    wk[f"exp_{which}"] = expected.reindex(d).to_numpy(float)
# keep holiday-years where both dates have data and a baseline
wk = wk.dropna(subset=["obs_actual", "exp_actual", "obs_observed", "exp_observed"])
wk["weekday_actual"] = wk["actual_date"].dt.day_name()
wk["pct_actual"] = (wk["obs_actual"] / wk["exp_actual"] - 1) * 100
wk["pct_observed"] = (wk["obs_observed"] / wk["exp_observed"] - 1) * 100

def pooled(g, which):
    """sum(observed)/sum(expected) - 1, as a %."""
    return (g[f"obs_{which}"].sum() / g[f"exp_{which}"].sum() - 1) * 100

summary = []
for name, g in list(wk.groupby("holiday")) + [("All six holidays", wk)]:
    row = {"holiday": name, "weekend_years": len(g),
           "pct_actual_date": pooled(g, "actual"),
           "pct_observed_date": pooled(g, "observed")}
    # Paired test across holiday-years: is the observed-date effect
    # different from the actual-date effect? (only with enough years)
    if len(g) >= 6:
        row["p_value"] = wilcoxon(g["pct_actual"], g["pct_observed"]).pvalue
    summary.append(row)
summary = pd.DataFrame(summary)
summary.round(3).to_csv("data/actual_vs_observed_weekend_years.csv", index=False)

print("\nB. Weekend years only: % difference from expected")
print(summary.to_string(index=False, float_format="%.3f"))
print("\nEvery weekend holiday-year:")
detail = wk[["holiday", "actual_date", "weekday_actual", "observed_date",
             "obs_actual", "exp_actual", "pct_actual",
             "obs_observed", "exp_observed", "pct_observed"]]
detail.to_csv("data/actual_vs_observed_weekend_detail.csv", index=False,
              float_format="%.1f")
print(detail.to_string(index=False, float_format="%.1f"))

# ---------------------------------------------------------------------------
# Figure 5 - weekend years: actual weekend date vs. observed weekday
#    Paired bars per holiday; n = number of weekend years.
# ---------------------------------------------------------------------------
s = summary.set_index("holiday").reindex(AFFECTED + ["All six holidays"])
s = s.dropna(subset=["weekend_years"])
y = np.arange(len(s))[::-1]
fig, ax = plt.subplots(figsize=(10, 5.5))
h = 0.36
ax.barh(y + h / 2, s["pct_actual_date"], height=h - 0.04, color="#2a6fdb",
        label="Actual date (Saturday or Sunday)")
ax.barh(y - h / 2, s["pct_observed_date"], height=h - 0.04, color="#e8833a",
        label="Observed weekday (Friday or Monday)")
for yi, v1, v2 in zip(y, s["pct_actual_date"], s["pct_observed_date"]):
    for yy, v in ((yi + h / 2, v1), (yi - h / 2, v2)):
        ax.text(v + (2 if v >= 0 else -2), yy, f"{v:+.0f}%", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5, color="#111827")
ax.axvline(0, color="#111827", linewidth=1)
ax.set_yticks(y, [f"{n}  (n={int(k)})" for n, k in zip(s.index, s["weekend_years"])])
ax.set_xlabel("% difference from expected incidents")
ax.set_title("Years when a fixed-date holiday fell on a weekend:\n"
             "effect on the actual date vs. on the observed weekday off",
             fontsize=11)
ax.set_xlim(-100, 140)
ax.grid(axis="x", color="#e5e7eb", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
fig.savefig("fig5_actual_vs_observed.png", dpi=150)
print("\nSaved fig5_actual_vs_observed.png")
plt.show()
