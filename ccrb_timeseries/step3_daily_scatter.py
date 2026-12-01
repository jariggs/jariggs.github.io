"""
Step 3 - Daily incident counts (Incident Date only).

From this step on, the analysis uses only the Incident Date field;
Incident Hour is no longer used.

Input : data/ccrb_complaints_2000_onward.csv  (output of step1_clean_data.py)
Output: data/daily_incident_counts.csv        (one row per calendar day)
        fig2_incidents_per_day_scatter.png    (scatterplot: date vs. incidents)
"""

# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
import pandas as pd                  # tabular data + datetime tools
import matplotlib.pyplot as plt      # plotting
import matplotlib.dates as mdates    # date formatting on the x-axis

# ---------------------------------------------------------------------------
# 2. Settings
# ---------------------------------------------------------------------------
CSV_PATH = "data/ccrb_complaints_2000_onward.csv"
DAILY_CSV = "data/daily_incident_counts.csv"
OUTPUT_PNG = "fig2_incidents_per_day_scatter.png"

# ---------------------------------------------------------------------------
# 3. Load only the Incident Date column and convert it to datetime
#    (the cleaned file stores dates as MM/DD/YYYY)
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH, usecols=["Incident Date"])
df["Incident Date"] = pd.to_datetime(df["Incident Date"], format="%m/%d/%Y")
print(f"Incidents loaded: {len(df):,}")

# ---------------------------------------------------------------------------
# 4. Count incidents per day
#    - value_counts() counts how many rows (incidents) share each date
#    - sort_index() puts the days in time order
#    - asfreq("D") inserts any calendar day with no incidents, and
#      fillna(0) records those days as zero. A regular daily index with
#      no gaps is required for decomposition and other time-series methods.
# ---------------------------------------------------------------------------
daily = (
    df["Incident Date"]
      .value_counts()
      .sort_index()
      .asfreq("D")
      .fillna(0)
      .astype(int)
      .rename("incidents")
)
daily.index.name = "date"

print(f"Days in series: {len(daily):,} "
      f"({daily.index.min():%m/%d/%Y} to {daily.index.max():%m/%d/%Y})")
print(f"Days with zero incidents: {(daily == 0).sum():,}")
print(daily.describe())

# Save the daily series so later steps can reuse it
daily.to_csv(DAILY_CSV, header=True)

# ---------------------------------------------------------------------------
# 5. Scatterplot: x = date, y = number of incidents on that day
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

# One dot per day. Small, semi-transparent dots keep ~9,800 points readable
# where they overlap.
ax.scatter(daily.index, daily.values, s=6, alpha=0.35,
           color="#2a6fdb", linewidths=0)

ax.set_title("CCRB complaints: number of incidents per day, "
             f"{daily.index.min():%b %Y} - {daily.index.max():%b %Y}")
ax.set_xlabel("Incident date")
ax.set_ylabel("Number of incidents per day")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_xlim(daily.index.min(), daily.index.max())
ax.set_ylim(bottom=0)
ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(OUTPUT_PNG, dpi=150)
print(f"Saved {OUTPUT_PNG}")
plt.show()
