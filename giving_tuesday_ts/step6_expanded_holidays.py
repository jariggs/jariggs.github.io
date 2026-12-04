"""
Giving Tuesday Time Series Project -- Step 6
Expanded holiday calendar (federal + major religious holidays) and the
updated analysis dataset with holiday exposure.

Holiday set from now on:
  * US federal holidays (as in Steps 4-5).
  * Christian : Ash Wednesday, Good Friday, Easter Sunday
  * Jewish    : Passover (8 days), Rosh Hashanah (2 days), Yom Kippur
  * Muslim    : Ramadan (whole month), Eid al-Fitr, Eid al-Adha
  * Hindu     : Diwali
All religious dates are computed by the `holidays` package's calendar
modules (Hebrew, Islamic and Hindu calendars), not typed in. Islamic dates
are astronomical estimates; actual observance can differ by a day
depending on moon sighting.

Multi-day holidays are stored as a start and end date. A respondent is
EXPOSED if their past-7-days window (the 7 days before their interview
date) overlaps any day of a holiday.

Input : Raw_survey_data_-_Week_219.xlsx, q11_weekly_clean.csv (Step 3)
Output: holidays_expanded_2026.csv   (one row per holiday)
        q11_model_data_v2.csv        (one row per survey week; replaces
                                      q11_model_data.csv from Step 5)
        respondent_exposure.csv      (one row per kept respondent; used in Step 7)
Packages: pandas, openpyxl, holidays (pip install holidays)
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import datetime as dt
import pandas as pd
import holidays
from dateutil.easter import easter
from holidays.calendars.hebrew import _HebrewLunisolar
from holidays.calendars.islamic import _IslamicLunar
from holidays.calendars.hindu import _HinduLunisolar

DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
SERIES_FILE = "q11_weekly_clean.csv"
Q11 = "Q11 - Made a financial donation to a registered charity."
WEEK = "qtaWeek"
YEAR = 2026
WIN_START, WIN_END = pd.Timestamp("2026-01-05"), pd.Timestamp("2026-11-22")

# ---------------------------------------------------------------------------
# 2. Build the holiday calendar: one row per holiday with start and end date
# ---------------------------------------------------------------------------
D = dt.timedelta
rows = []
def add(name, group, start, end=None):
    rows.append({"holiday": name, "group": group,
                 "start": pd.Timestamp(start), "end": pd.Timestamp(end or start)})

# (a) Federal (observed=True adds the Friday observance of Sat July 4)
for d, name in holidays.US(years=YEAR, observed=True).items():
    add(name, "Federal", d)

# (b) Christian (Western dates, from Easter)
e = easter(YEAR)
add("Ash Wednesday", "Christian", e - D(days=46))
add("Good Friday", "Christian", e - D(days=2))
add("Easter Sunday", "Christian", e)

# (c) Jewish (Hebrew calendar). Dates are the first full day; observance
#     begins the evening before. Passover lasts 8 days outside Israel,
#     Rosh Hashanah 2 days.
heb = _HebrewLunisolar()
pas = heb.passover_date(YEAR)
add("Passover", "Jewish", pas, pas + D(days=7))
rh = heb.rosh_hashanah_date(YEAR)
add("Rosh Hashanah", "Jewish", rh, rh + D(days=1))
add("Yom Kippur", "Jewish", heb.yom_kippur_date(YEAR))

# (d) Muslim (Islamic lunar calendar; the functions return (date, flag)
#     pairs for Hijri years overlapping YEAR, so keep this year's date).
isl = _IslamicLunar()
pick = lambda gen: next(d for d, _ in gen if d.year == YEAR)
eid_fitr = pick(isl.eid_al_fitr_dates(YEAR))
add("Ramadan", "Muslim", pick(isl.ramadan_beginning_dates(YEAR)),
    eid_fitr - D(days=1))                      # Ramadan ends the day before Eid
add("Eid al-Fitr", "Muslim", eid_fitr)
add("Eid al-Adha", "Muslim", pick(isl.eid_al_adha_dates(YEAR)))

# (e) Hindu
add("Diwali", "Hindu", _HinduLunisolar().diwali_date(YEAR)[0])

hol = pd.DataFrame(rows)
hol = hol[(hol["end"] >= WIN_START) & (hol["start"] <= WIN_END)]
hol = hol.sort_values("start").reset_index(drop=True)
hol["days"] = (hol["end"] - hol["start"]).dt.days + 1
hol["religious"] = (hol["group"] != "Federal").astype(int)
# One "event" label per holiday; the two July 4 dates are one event
hol["event"] = hol["holiday"].replace({"Independence Day (observed)": "Independence Day"})
pd.set_option("display.width", 200, "display.max_rows", None, "display.max_colwidth", 50)
print(hol.assign(start=hol["start"].dt.date, end=hol["end"].dt.date))

# ---------------------------------------------------------------------------
# 3. Respondents kept in Step 3 (contradictory Yes answers removed)
# ---------------------------------------------------------------------------
header = pd.read_excel(DATA_FILE, nrows=0).columns
NONE_BOX = next(c for c in header if c.startswith("Q13BAxNone_1"))
r = pd.read_excel(DATA_FILE, usecols=["pmid", "Start Time", WEEK, Q11, NONE_BOX])
r["y"] = r[Q11].str.strip().str.endswith("Yes").astype(int)
r = r[~((r["y"] == 1) & r[NONE_BOX].astype(str).str.startswith("I have not"))].copy()
r["iv_date"] = pd.to_datetime(
    r["Start Time"].str.replace(" - ", " ", regex=False)
                   .str.replace(r"\s+E[SD]T$", "", regex=True),
    format="%d %b %Y %H:%M:%S").dt.normalize()
print(f"Respondents: {len(r):,}")

# ---------------------------------------------------------------------------
# 4. Exposure per interview date: which holiday events overlap the window
#    [interview - 7 days, interview - 1 day]?
# ---------------------------------------------------------------------------
def events_in_window(d):
    lo, hi = d - pd.Timedelta(days=7), d - pd.Timedelta(days=1)
    m = (hol["start"] <= hi) & (hol["end"] >= lo)
    return hol.loc[m, ["event", "religious"]]

look = []
for d in r["iv_date"].unique():
    ev = events_in_window(d)
    look.append({"iv_date": d,
                 "events": "; ".join(dict.fromkeys(ev["event"])),
                 "exp_any": int(len(ev) > 0),
                 "exp_federal": int((ev["religious"] == 0).any()),
                 "exp_religious": int((ev["religious"] == 1).any())})
r = r.merge(pd.DataFrame(look), on="iv_date", how="left")

# ---------------------------------------------------------------------------
# 5. Weekly shares exposed and the updated analysis dataset
# ---------------------------------------------------------------------------
wk = r.groupby(WEEK).agg(
    share_exposed=("exp_any", "mean"),
    share_exposed_federal=("exp_federal", "mean"),
    share_exposed_religious=("exp_religious", "mean"),
    holidays_in_windows=("events", lambda s: "; ".join(
        e for e in dict.fromkeys(hol["event"])
        if any(e in x.split("; ") for x in s))),
).round(3)
series = pd.read_csv(SERIES_FILE)
model = series.merge(wk, left_on="survey_week", right_index=True, how="left")
assert len(model) == 45 and model["share_exposed"].notna().all()

print(model[["week_start", "survey_week", "pct_yes", "share_exposed",
             "share_exposed_federal", "share_exposed_religious",
             "holidays_in_windows"]].to_string(index=False))
print("Weeks with any exposure:", (model["share_exposed"] > 0).sum(), "of 45")

# ---------------------------------------------------------------------------
# 6. Save
# ---------------------------------------------------------------------------
hol.assign(start=hol["start"].dt.date, end=hol["end"].dt.date).to_csv(
    "holidays_expanded_2026.csv", index=False)
model.to_csv("q11_model_data_v2.csv", index=False)
r[["pmid", WEEK, "iv_date", "y", "events", "exp_any", "exp_federal",
   "exp_religious"]].to_csv("respondent_exposure.csv", index=False)
print("Saved holidays_expanded_2026.csv, q11_model_data_v2.csv, respondent_exposure.csv")
