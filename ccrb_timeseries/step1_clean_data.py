"""
Step 1 - Clean the CCRB complaint data.

Input : data/ccrb_complaints_original.csv  (file as received, 136,681 incident rows)
Output: data/ccrb_complaints_2000_onward.csv

Cleaning rules:
  1. Remove records whose Incident Date is incomplete:
       - blank dates (only the hour is filled in)
       - partial dates with underscores, e.g. "2013-__-__", "2019-05-__", "2024-__-02"
  2. Remove records dated before 1 January 2000.

Columns:
    Incident Date  - month/day/year of the incident
    Incident Hour  - hour of the day, 0-23 (0 = 12 am, 23 = 11 pm)
"""

import pandas as pd

RAW_CSV = "data/ccrb_complaints_original.csv"
CLEAN_CSV = "data/ccrb_complaints_2000_onward.csv"
CUTOFF = pd.Timestamp("2000-01-01")

# ---------------------------------------------------------------------------
# 1. Load. dtype=str keeps the dates exactly as written in the file, and
#    keep_default_na=False keeps blank dates as "" so they can be counted.
# ---------------------------------------------------------------------------
raw = pd.read_csv(RAW_CSV, dtype={"Incident Date": str},
                  keep_default_na=False)
raw["Incident Date"] = raw["Incident Date"].str.strip()
print(f"Rows in original file: {len(raw):,}")

# ---------------------------------------------------------------------------
# 2. Identify incomplete dates
# ---------------------------------------------------------------------------
is_blank = raw["Incident Date"] == ""
is_partial = raw["Incident Date"].str.contains("_", regex=False)
print(f"  Blank dates:            {is_blank.sum():,}")
print(f"  Partial dates (has _):  {is_partial.sum():,}")

df = raw[~(is_blank | is_partial)].copy()

# ---------------------------------------------------------------------------
# 3. Parse the complete dates (month/day/two-digit year).
#    "%y" maps 00-68 to 2000-2068 and 69-99 to 1969-1999, which is correct
#    for this file (its oldest record is 6/1/73). errors="raise" stops the
#    script if any date in an unexpected format is still present.
# ---------------------------------------------------------------------------
df["date"] = pd.to_datetime(df["Incident Date"], format="%m/%d/%y",
                            errors="raise")

# ---------------------------------------------------------------------------
# 4. Drop records before 2000
# ---------------------------------------------------------------------------
is_pre2000 = df["date"] < CUTOFF
print(f"  Dated before 2000:      {is_pre2000.sum():,}")
df = df[~is_pre2000]

# ---------------------------------------------------------------------------
# 5. Sanity checks on the cleaned data
# ---------------------------------------------------------------------------
assert df["Incident Hour"].between(0, 23).all(), "hour outside 0-23"
assert df["date"].min() >= CUTOFF

# ---------------------------------------------------------------------------
# 6. Save. Dates are written as MM/DD/YYYY (four-digit year) so the
#    century can never be misread by Excel or another program.
#    Rows are sorted by date and hour.
# ---------------------------------------------------------------------------
df = df.sort_values(["date", "Incident Hour"])
out = pd.DataFrame({
    "Incident Date": df["date"].dt.strftime("%m/%d/%Y"),
    "Incident Hour": df["Incident Hour"],
})
out.to_csv(CLEAN_CSV, index=False)

print(f"Rows kept: {len(out):,}  "
      f"({len(raw) - len(out):,} removed)")
print(f"Date range: {df['date'].min():%m/%d/%Y} to {df['date'].max():%m/%d/%Y}")
print(f"Saved {CLEAN_CSV}")
