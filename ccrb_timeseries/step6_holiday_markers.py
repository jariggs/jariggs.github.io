"""
Step 6 - Build the holiday marker file used for all modelling.

DECISION: holidays are marked on their ACTUAL calendar date, never on the
weekday they are observed on. Step 5 showed incident effects follow the
actual date (e.g. New Year's Day +126% on the actual weekend date vs -19%
on the observed weekday), so observed dates would dilute the real effects.

Input : data/nyc_holidays_2000_2026.csv  (output of step4_holiday_analysis.py)
Output: data/holiday_markers.csv
        One row per calendar day, 01/01/2000 to 10/26/2026, with
          - is_holiday:   1 if the day is any holiday or notable date
          - one 0/1 column per holiday (e.g. hol_new_years_day)
        These columns can be passed directly to a model as regressors.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# 1. Load the holiday calendar and keep ONLY the actual dates.
#    The observed_date column is deliberately dropped here.
# ---------------------------------------------------------------------------
hol = pd.read_csv("data/nyc_holidays_2000_2026.csv", parse_dates=["actual_date"])
hol = hol[["actual_date", "holiday", "type"]].rename(columns={"actual_date": "date"})

# ---------------------------------------------------------------------------
# 2. Daily index matching the incident series from Step 3
# ---------------------------------------------------------------------------
daily = pd.read_csv("data/daily_incident_counts.csv", parse_dates=["date"],
                    index_col="date")
days = daily.index

# ---------------------------------------------------------------------------
# 3. One 0/1 indicator column per holiday, named hol_<holiday>
#    e.g. "New Year's Day" -> hol_new_years_day
# ---------------------------------------------------------------------------
def col_name(name):
    clean = "".join(ch if ch.isalnum() else "_" for ch in name.lower().replace("'", ""))
    return "hol_" + "_".join(p for p in clean.split("_") if p)

markers = pd.DataFrame(index=days)
for name, grp in hol.groupby("holiday"):
    markers[col_name(name)] = days.isin(grp["date"]).astype(int)
markers.insert(0, "is_holiday", (markers.sum(axis=1) > 0).astype(int))
markers.index.name = "date"

# ---------------------------------------------------------------------------
# 4. Checks: every marker falls on an actual holiday date, and no observed-
#    only date (e.g. Friday 3 July 2015) is marked
# ---------------------------------------------------------------------------
full = pd.read_csv("data/nyc_holidays_2000_2026.csv",
                   parse_dates=["actual_date", "observed_date"])
observed_only = set(full["observed_date"]) - set(full["actual_date"])
marked = set(markers.index[markers["is_holiday"] == 1])
assert not (marked & observed_only), "an observed-only date was marked"

markers.to_csv("data/holiday_markers.csv")
print(f"Days: {len(markers):,}   holiday days marked: {markers['is_holiday'].sum()}")
print(f"Observed-only dates left unmarked: {len(observed_only)}")
print(markers.sum().drop("is_holiday").sort_index().to_string())
