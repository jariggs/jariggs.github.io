"""
Giving Tuesday Time Series Project -- Step 1
Build a weekly time series of the share of respondents answering "Yes" to:
    Q11 - Made a financial donation to a registered charity.

Input : Raw_survey_data_-_Week_219.xlsx (one row per survey respondent)
Output: q11_weekly_pct_yes.csv (one row per survey week)
"""

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
import pandas as pd  # data loading, cleaning and aggregation

# ---------------------------------------------------------------------------
# 2. Settings -- change these paths to match your own machine
# ---------------------------------------------------------------------------
DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
OUTPUT_FILE = "q11_weekly_pct_yes.csv"

# Exact column header of the question we analyse
Q11_COL = "Q11 - Made a financial donation to a registered charity."
WEEK_COL = "qtaWeek"        # survey week number assigned by the survey vendor
START_COL = "Start Time"    # timestamp when the respondent began the survey

# ---------------------------------------------------------------------------
# 3. Load only the columns we need (the file has 361 columns)
# ---------------------------------------------------------------------------
df = pd.read_excel(DATA_FILE, usecols=[START_COL, WEEK_COL, Q11_COL])
print(f"Rows loaded: {len(df):,}")

# ---------------------------------------------------------------------------
# 4. Parse the start timestamp
#    Raw format example: "12 Jan 2026 - 10:25:28 EST"
#    We drop the " - " separator and the time-zone label (EST/EDT), since
#    only the calendar date is needed to identify the week.
# ---------------------------------------------------------------------------
df["start_dt"] = pd.to_datetime(
    df[START_COL]
    .str.replace(" - ", " ", regex=False)
    .str.replace(r"\s+E[SD]T$", "", regex=True),
    format="%d %b %Y %H:%M:%S",
)

# ---------------------------------------------------------------------------
# 5. Recode the answer to a 0/1 indicator
#    Answers are bilingual labels: "Oui Yes" and "Non No".
#    We match on the English word so the code is robust to the French prefix.
# ---------------------------------------------------------------------------
answers = df[Q11_COL].astype(str).str.strip().str.lower()
df["yes"] = answers.str.endswith("yes").astype(int)
df["valid"] = answers.str.endswith("yes") | answers.str.endswith("no")
print("Answer counts:\n", df[Q11_COL].value_counts(dropna=False))

# Keep only valid Yes/No answers (all rows are valid in this file, but this
# guards against blanks or other codes in future data releases)
df = df[df["valid"]]

# ---------------------------------------------------------------------------
# 6. Aggregate by survey week
#    Week start date = the Monday of the week in which fielding began.
#    (Fielding normally starts Monday; in weeks 205 and 214 it began on a
#    Tuesday -- week 214 after the Columbus Day holiday -- so we normalise to Monday to keep an
#    evenly spaced weekly index, which time series models require.)
# ---------------------------------------------------------------------------
weekly = (
    df.groupby(WEEK_COL)
    .agg(first_response=("start_dt", "min"),
         n_yes=("yes", "sum"),
         n_total=("yes", "size"))
    .reset_index()
)
weekly["week_start"] = (
    weekly["first_response"].dt.to_period("W-SUN").dt.start_time.dt.date
)
weekly["pct_yes"] = (100 * weekly["n_yes"] / weekly["n_total"]).round(2)

# Final tidy table, indexed by week start date
weekly = weekly[["week_start", WEEK_COL, "n_yes", "n_total", "pct_yes"]]
weekly = weekly.rename(columns={WEEK_COL: "survey_week"}).set_index("week_start")

# Sanity check: the series should be a regular weekly sequence with no gaps
idx = pd.to_datetime(weekly.index)
assert (idx.to_series().diff().dropna() == pd.Timedelta(days=7)).all(), \
    "Gap or duplicate in weekly index"

# ---------------------------------------------------------------------------
# 7. Display and save
# ---------------------------------------------------------------------------
pd.set_option("display.max_rows", None)
print(weekly)
weekly.to_csv(OUTPUT_FILE)
print(f"Saved {len(weekly)} weeks to {OUTPUT_FILE}")
