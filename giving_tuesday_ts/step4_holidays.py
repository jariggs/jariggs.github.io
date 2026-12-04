"""
Giving Tuesday Time Series Project -- Step 4
Holiday calendar for the survey period and holiday flags for each survey week.

Q11 asks about behaviour in the PAST 7 DAYS. A survey week that opens on
Monday mostly covers the PREVIOUS calendar week, so for each survey week we
flag holidays both in the survey week itself and in the week before it.

Input : q11_weekly_clean.csv (Step 3 output: one row per survey week)
        Raw_survey_data_-_Week_219.xlsx (interview dates, for exposure shares)
Output: holidays_2026.csv          (one row per holiday)
        survey_weeks_holidays.csv  (one row per survey week, with flags)
Packages: pandas, holidays   ->   pip install pandas holidays
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import datetime as dt
import pandas as pd
import holidays                      # maintained library of public holidays
from dateutil.easter import easter   # Western Easter date for a given year

WEEKS_FILE = "q11_weekly_clean.csv"
DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
YEARS = [2025, 2026]                 # 2025 needed for the week before Jan 12

# ---------------------------------------------------------------------------
# 2. Survey weeks (Monday start dates) from Step 3
# ---------------------------------------------------------------------------
weeks = pd.read_csv(WEEKS_FILE, parse_dates=["week_start"])[
    ["week_start", "survey_week", "pct_yes"]]
weeks["week_end"] = weeks["week_start"] + pd.Timedelta(days=6)   # Sunday
weeks["prior_start"] = weeks["week_start"] - pd.Timedelta(days=7)
weeks["prior_end"] = weeks["week_start"] - pd.Timedelta(days=1)
period_start, period_end = weeks["prior_start"].min(), weeks["week_end"].max()
print(f"Survey weeks: {weeks['week_start'].min():%b %d} to "
      f"{weeks['week_end'].max():%b %d, %Y}; holiday window starts "
      f"{period_start:%b %d, %Y} (prior week of the first survey week)")

# ---------------------------------------------------------------------------
# 3. Build the holiday list
#    (a) US federal holidays from the `holidays` package. observed=True adds
#        the weekday a weekend holiday is observed on (e.g. July 4, 2026 is a
#        Saturday, so it is observed Friday July 3).
#    (b) Widely observed non-federal days that plausibly affect giving.
#        These are computed by rule, not typed in, so the code works for
#        any year.
# ---------------------------------------------------------------------------
rows = []
for d, name in holidays.US(years=YEARS, observed=True).items():
    rows.append({"date": d, "holiday": name, "type": "Federal"})

def nth_weekday(year, month, weekday, n):
    """Date of the n-th given weekday (Mon=0 .. Sun=6) of a month."""
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))

for y in YEARS:
    rows += [
        {"date": dt.date(y, 2, 14), "holiday": "Valentine's Day", "type": "Observance"},
        {"date": easter(y) - dt.timedelta(days=2), "holiday": "Good Friday", "type": "Observance"},
        {"date": easter(y), "holiday": "Easter Sunday", "type": "Observance"},
        {"date": nth_weekday(y, 5, 6, 2), "holiday": "Mother's Day", "type": "Observance"},
        {"date": nth_weekday(y, 6, 6, 3), "holiday": "Father's Day", "type": "Observance"},
        {"date": dt.date(y, 10, 31), "holiday": "Halloween", "type": "Observance"},
    ]

hol = pd.DataFrame(rows)
hol["date"] = pd.to_datetime(hol["date"])
# Keep only holidays inside the window covered by survey weeks and prior weeks
hol = (hol[(hol["date"] >= period_start) & (hol["date"] <= period_end)]
       .sort_values("date").reset_index(drop=True))
hol["weekday"] = hol["date"].dt.day_name()

# ---------------------------------------------------------------------------
# 4. Map each holiday to the survey week it falls in, and to the survey
#    week that FOLLOWS it (the week whose "past 7 days" covers it)
# ---------------------------------------------------------------------------
def week_containing(d):
    hit = weeks[(weeks["week_start"] <= d) & (weeks["week_end"] >= d)]
    return int(hit["survey_week"].iloc[0]) if len(hit) else pd.NA

hol["in_survey_week"] = hol["date"].apply(week_containing)
hol["next_survey_week"] = hol["date"].apply(
    lambda d: week_containing(d + pd.Timedelta(days=7)))
pd.set_option("display.width", 160, "display.max_rows", None)
print(hol.assign(date=hol["date"].dt.date))

# ---------------------------------------------------------------------------
# 5. Flags for each survey week
#    holiday_this_week  : a holiday falls Monday-Sunday of the survey week
#    holiday_prior_week : a holiday falls in the 7 days before the week starts
#    Separate flags for federal holidays only, so models can use either set.
# ---------------------------------------------------------------------------
def names_between(a, b, types=("Federal", "Observance")):
    m = hol[(hol["date"] >= a) & (hol["date"] <= b) & hol["type"].isin(types)]
    return "; ".join(m["holiday"]) if len(m) else ""

weeks["holidays_this_week"] = [names_between(a, b) for a, b in
                               zip(weeks["week_start"], weeks["week_end"])]
weeks["holidays_prior_week"] = [names_between(a, b) for a, b in
                                zip(weeks["prior_start"], weeks["prior_end"])]
weeks["holiday_this_week"] = (weeks["holidays_this_week"] != "").astype(int)
weeks["holiday_prior_week"] = (weeks["holidays_prior_week"] != "").astype(int)
weeks["federal_this_week"] = [int(names_between(a, b, ("Federal",)) != "") for a, b
                              in zip(weeks["week_start"], weeks["week_end"])]
weeks["federal_prior_week"] = [int(names_between(a, b, ("Federal",)) != "") for a, b
                               in zip(weeks["prior_start"], weeks["prior_end"])]

# ---------------------------------------------------------------------------
# 5b. Exposure share: fraction of each week's respondents whose own
#     "past 7 days" window (the 7 days before their interview date) contains
#     at least one holiday. A Monday holiday in the survey week falls inside
#     the window of everyone interviewed later that week, so the calendar
#     flags above are only an approximation; this measure is exact per person.
# ---------------------------------------------------------------------------
resp = pd.read_excel(DATA_FILE, usecols=["Start Time", "qtaWeek"])
resp["iv_date"] = pd.to_datetime(
    resp["Start Time"].str.replace(" - ", " ", regex=False)
                      .str.replace(r"\s+E[SD]T$", "", regex=True),
    format="%d %b %Y %H:%M:%S").dt.normalize()
hol_dates = hol["date"].dt.normalize().values
def window_has_holiday(iv):
    lo, hi = iv - pd.Timedelta(days=7), iv - pd.Timedelta(days=1)
    return bool(((hol_dates >= lo) & (hol_dates <= hi)).any())
resp["exposed"] = resp["iv_date"].map(
    {d: window_has_holiday(d) for d in resp["iv_date"].unique()})
weeks["holiday_exposure"] = weeks["survey_week"].map(
    resp.groupby("qtaWeek")["exposed"].mean()).round(3)

out = weeks[["week_start", "survey_week", "pct_yes", "holidays_this_week",
             "holidays_prior_week", "holiday_this_week", "holiday_prior_week",
             "federal_this_week", "federal_prior_week", "holiday_exposure"]].copy()
out["week_start"] = out["week_start"].dt.date
print(out[out[["holiday_this_week", "holiday_prior_week"]].any(axis=1)]
      .drop(columns=["holidays_this_week", "holidays_prior_week"]))
print("Weeks with a holiday this week :", out["holiday_this_week"].sum(),
      "| prior week:", out["holiday_prior_week"].sum(),
      "| federal prior week:", out["federal_prior_week"].sum())

# Quick descriptive comparison (not a formal test)
print(out.groupby("holiday_prior_week")["pct_yes"].agg(["mean", "count"]).round(2))

# ---------------------------------------------------------------------------
# 6. Save
# ---------------------------------------------------------------------------
hol.assign(date=hol["date"].dt.date).to_csv("holidays_2026.csv", index=False)
out.to_csv("survey_weeks_holidays.csv", index=False)
print("Saved holidays_2026.csv and survey_weeks_holidays.csv")
