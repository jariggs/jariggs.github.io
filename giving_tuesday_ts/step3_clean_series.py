"""
Giving Tuesday Time Series Project -- Step 3
Build the final analysis series for
    Q11 - Made a financial donation to a registered charity.

Decisions taken after the Step 2 data review:
  1. Remove contradictory Yes answers: respondents who said Yes to Q11 but
     then ticked "I have not given money to this type of recipient within
     just the past 7 days" at the follow-up amount question (Q13BA).
     These respondents are dropped entirely (numerator and denominator).
  2. Use unweighted data only (the survey WEIGHT column is NOT used).
  3. Weeks before April 6, 2026 (survey weeks 175-186) had ~100 respondents;
     later weeks had ~200. Scale the counts of those early weeks by
     200 / (original respondents that week) so they sit on the same
     ~200-respondent footing as later weeks.
     NOTE: scaling changes the counts, not the percentages. The scaled counts
     are not real interviews, so the actual (unscaled) counts are kept for
     any calculation of sampling error.

Input : Raw_survey_data_-_Week_219.xlsx
Output: q11_weekly_clean.csv
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import pandas as pd

DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
OUTPUT_FILE = "q11_weekly_clean.csv"

Q11 = "Q11 - Made a financial donation to a registered charity."
WEEK = "qtaWeek"
START = "Start Time"
NONE_BOX_PREFIX = "Q13BAxNone_1"     # "I have not given money..." checkbox
SIZE_CHANGE_WEEK = 187               # first ~200-respondent week (Apr 6, 2026)
TARGET_N = 200                       # respondents per week to scale to

# ---------------------------------------------------------------------------
# 2. Load the columns we need
#    The none-box header is just "Q13BAxNone_1 - ", so we find it by prefix.
# ---------------------------------------------------------------------------
header = pd.read_excel(DATA_FILE, nrows=0).columns
NONE_BOX = next(c for c in header if c.startswith(NONE_BOX_PREFIX))
df = pd.read_excel(DATA_FILE, usecols=[START, WEEK, Q11, NONE_BOX])
print(f"Respondents loaded: {len(df):,}")

# ---------------------------------------------------------------------------
# 3. Recode Q11 and parse the start date (same as Step 1)
# ---------------------------------------------------------------------------
df["yes"] = df[Q11].str.strip().str.endswith("Yes").astype(int)
df["start_dt"] = pd.to_datetime(
    df[START].str.replace(" - ", " ", regex=False)
             .str.replace(r"\s+E[SD]T$", "", regex=True),
    format="%d %b %Y %H:%M:%S")

# Original respondents per week (before any removal) -- used for scaling
n_original = df.groupby(WEEK).size().rename("n_original")

# ---------------------------------------------------------------------------
# 4. Remove contradictory Yes answers
# ---------------------------------------------------------------------------
contradiction = (df["yes"] == 1) & df[NONE_BOX].astype(str).str.startswith("I have not")
print(f"Contradictory Yes answers removed: {contradiction.sum()} "
      f"of {df['yes'].sum()} Yes answers")
removed_by_week = contradiction.groupby(df[WEEK]).sum().rename("removed")
df = df[~contradiction]
print(f"Respondents kept: {len(df):,}")

# ---------------------------------------------------------------------------
# 5. Weekly unweighted counts
# ---------------------------------------------------------------------------
weekly = (df.groupby(WEEK)
            .agg(first_response=("start_dt", "min"),
                 yes_actual=("yes", "sum"),
                 total_actual=("yes", "size"))
            .join(n_original).join(removed_by_week))
# Week start = Monday of the week fieldwork began (see Step 1)
weekly["week_start"] = weekly["first_response"].dt.to_period("W-SUN").dt.start_time.dt.date

# ---------------------------------------------------------------------------
# 6. Scale weeks before April 6 to a 200-respondent basis
#    factor = 200 / original respondents that week (e.g. 200/102 = 1.96);
#    weeks from April 6 onward keep factor 1.
# ---------------------------------------------------------------------------
weekly["scale_factor"] = 1.0
early = weekly.index < SIZE_CHANGE_WEEK
weekly.loc[early, "scale_factor"] = TARGET_N / weekly.loc[early, "n_original"]
weekly["yes_scaled"] = weekly["yes_actual"] * weekly["scale_factor"]
weekly["total_scaled"] = weekly["total_actual"] * weekly["scale_factor"]

# ---------------------------------------------------------------------------
# 7. Percentage Yes (identical whether computed from actual or scaled counts)
# ---------------------------------------------------------------------------
weekly["pct_yes"] = 100 * weekly["yes_scaled"] / weekly["total_scaled"]
assert ((weekly["pct_yes"] - 100 * weekly["yes_actual"] / weekly["total_actual"])
        .abs() < 1e-9).all()

# ---------------------------------------------------------------------------
# 8. Final table, indexed by week start date
# ---------------------------------------------------------------------------
final = (weekly.reset_index()
         .rename(columns={WEEK: "survey_week"})
         [["week_start", "survey_week", "n_original", "removed", "yes_actual",
           "total_actual", "scale_factor", "yes_scaled", "total_scaled", "pct_yes"]]
         .set_index("week_start")
         .round({"scale_factor": 4, "yes_scaled": 1, "total_scaled": 1, "pct_yes": 2}))

pd.set_option("display.max_rows", None, "display.width", 200)
print(final)
print(f"Overall % Yes (actual counts): "
      f"{100 * final['yes_actual'].sum() / final['total_actual'].sum():.2f}%")
print(f"Overall % Yes (scaled counts): "
      f"{100 * final['yes_scaled'].sum() / final['total_scaled'].sum():.2f}%")
final.to_csv(OUTPUT_FILE)
print(f"Saved {len(final)} weeks to {OUTPUT_FILE}")
