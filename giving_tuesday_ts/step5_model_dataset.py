"""
Giving Tuesday Time Series Project -- Step 5
Analysis dataset going forward: the cleaned weekly Q11 series (Step 3) plus
a holiday exposure variable built from federal and religious holidays only.

Decisions (from Step 4 review):
  * Holidays kept: US federal holidays and religious holidays (Good Friday,
    Easter Sunday). Non-religious observances (Valentine's Day, Mother's Day,
    Father's Day, Halloween) are dropped.
  * Holiday variable = SHARE EXPOSED: the share of a week's respondents whose
    own "past 7 days" window (the 7 days before their interview date)
    contains at least one of these holidays. The simple this-week /
    prior-week calendar flags are no longer used.
  * Exposure is computed over the respondents kept in Step 3 (contradictory
    Yes answers removed), so it describes the same people as the series.

Input : Raw_survey_data_-_Week_219.xlsx, q11_weekly_clean.csv,
        holidays_2026.csv (Step 4)
Output: q11_model_data.csv  (one row per survey week)
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import pandas as pd

DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
SERIES_FILE = "q11_weekly_clean.csv"
HOLIDAY_FILE = "holidays_2026.csv"
OUTPUT_FILE = "q11_model_data.csv"
Q11 = "Q11 - Made a financial donation to a registered charity."
WEEK = "qtaWeek"
RELIGIOUS = ["Good Friday", "Easter Sunday"]     # religious holidays kept

# ---------------------------------------------------------------------------
# 2. Holiday list: keep federal + religious, label each holiday's group
# ---------------------------------------------------------------------------
hol = pd.read_csv(HOLIDAY_FILE, parse_dates=["date"])
hol["group"] = None
hol.loc[hol["type"] == "Federal", "group"] = "Federal"
hol.loc[hol["holiday"].isin(RELIGIOUS), "group"] = "Religious"
dropped = hol.loc[hol["group"].isna(), "holiday"].tolist()
hol = hol.dropna(subset=["group"]).reset_index(drop=True)
print("Dropped (non-religious observances):", dropped)
print(hol[["date", "weekday", "holiday", "group"]].assign(date=hol["date"].dt.date))

# ---------------------------------------------------------------------------
# 3. Respondents kept in Step 3 (same removal rule) and their interview dates
# ---------------------------------------------------------------------------
header = pd.read_excel(DATA_FILE, nrows=0).columns
NONE_BOX = next(c for c in header if c.startswith("Q13BAxNone_1"))
resp = pd.read_excel(DATA_FILE, usecols=["Start Time", WEEK, Q11, NONE_BOX])
contradiction = (resp[Q11].str.strip().str.endswith("Yes")
                 & resp[NONE_BOX].astype(str).str.startswith("I have not"))
resp = resp[~contradiction].copy()
resp["iv_date"] = pd.to_datetime(
    resp["Start Time"].str.replace(" - ", " ", regex=False)
                      .str.replace(r"\s+E[SD]T$", "", regex=True),
    format="%d %b %Y %H:%M:%S").dt.normalize()
print(f"Respondents used for exposure: {len(resp):,}")

# ---------------------------------------------------------------------------
# 4. Exposure: does the respondent's window [interview - 7, interview - 1]
#    contain a holiday? Computed once per distinct interview date.
#    Separate shares for federal, religious and either.
# ---------------------------------------------------------------------------
def exposed(iv_date, dates):
    lo, hi = iv_date - pd.Timedelta(days=7), iv_date - pd.Timedelta(days=1)
    return bool(((dates >= lo) & (dates <= hi)).any())

def names_in_window(iv_date):
    lo, hi = iv_date - pd.Timedelta(days=7), iv_date - pd.Timedelta(days=1)
    return set(hol.loc[(hol["date"] >= lo) & (hol["date"] <= hi), "holiday"])

days = pd.Series(resp["iv_date"].unique())
fed = hol.loc[hol["group"] == "Federal", "date"]
rel = hol.loc[hol["group"] == "Religious", "date"]
lookup = pd.DataFrame({
    "iv_date": days,
    "exp_federal": [exposed(d, fed) for d in days],
    "exp_religious": [exposed(d, rel) for d in days],
    "names": [names_in_window(d) for d in days],
})
lookup["exp_any"] = lookup["exp_federal"] | lookup["exp_religious"]
resp = resp.merge(lookup, on="iv_date", how="left")

wk = resp.groupby(WEEK).agg(
    share_exposed=("exp_any", "mean"),
    share_exposed_federal=("exp_federal", "mean"),
    share_exposed_religious=("exp_religious", "mean"),
    holidays_in_windows=("names", lambda s: "; ".join(
        h for h in hol["holiday"] if any(h in x for x in s))),
).round(3)

# ---------------------------------------------------------------------------
# 5. Join to the Step 3 series and save the analysis dataset
# ---------------------------------------------------------------------------
series = pd.read_csv(SERIES_FILE)
model = series.merge(wk, left_on="survey_week", right_index=True, how="left")
assert len(model) == 45 and model["share_exposed"].notna().all()
model.to_csv(OUTPUT_FILE, index=False)

pd.set_option("display.width", 200, "display.max_rows", None, "display.max_colwidth", 60)
print(model[["week_start", "survey_week", "pct_yes", "share_exposed",
             "share_exposed_federal", "share_exposed_religious",
             "holidays_in_windows"]])
print("Weeks with any exposure:", (model["share_exposed"] > 0).sum(),
      "| mean share in those weeks:",
      round(model.loc[model["share_exposed"] > 0, "share_exposed"].mean(), 3))
print("Correlation % Yes vs share exposed:",
      round(model["pct_yes"].corr(model["share_exposed"]), 3))
print(f"Saved {OUTPUT_FILE}")
