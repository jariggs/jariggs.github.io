"""
Step 2 - Plot incidents over time.

Input : data/ccrb_complaints_2000_onward.csv  (output of step1_clean_data.py)
Output: a scatterplot with date-and-time on the x-axis and the number of
        incidents in each hour on the y-axis.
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
OUTPUT_PNG = "fig1_incidents_per_hour_scatter.png"

# ---------------------------------------------------------------------------
# 3. Load the cleaned CSV
# ---------------------------------------------------------------------------
df = pd.read_csv(CSV_PATH)
print(f"Rows loaded: {len(df):,}")

# ---------------------------------------------------------------------------
# 4. Build a single timestamp from the date and the hour
#    (the cleaned file uses MM/DD/YYYY, so the format is "%m/%d/%Y")
# ---------------------------------------------------------------------------
df["date"] = pd.to_datetime(df["Incident Date"], format="%m/%d/%Y")
df["timestamp"] = df["date"] + pd.to_timedelta(df["Incident Hour"], unit="h")
print(f"Range: {df['timestamp'].min()}  to  {df['timestamp'].max()}")

# ---------------------------------------------------------------------------
# 5. Count incidents per hour
#    - groupby counts the rows (incidents) sharing a timestamp
#    - asfreq("h") inserts every missing hour, and fillna(0) records
#      those hours as zero incidents. A regular, gap-free hourly index is
#      required for later steps (resampling, decomposition, ACF, models).
# ---------------------------------------------------------------------------
hourly = (
    df.groupby("timestamp")
      .size()
      .rename("incidents")
      .asfreq("h")
      .fillna(0)
      .astype(int)
)
print(f"Hours in series: {len(hourly):,}")
print(hourly.describe())

# Save the hourly series so later steps can reuse it
hourly.to_csv("data/hourly_incident_counts.csv", header=True)

# A 30-day rolling mean of the hourly counts makes the long-run trend
# visible through the dense cloud of points. min_periods requires a full
# 30 days (720 hours) of data, so the line does not spike at the start.
trend = hourly.rolling("30D", min_periods=24 * 30).mean()

# ---------------------------------------------------------------------------
# 6. Plot: x = date and time, y = number of incidents in that hour
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6))

# Hours with at least one incident, as small semi-transparent dots
# (zero-incident hours are kept in the series but not drawn, as they
#  would only form a solid band along the x-axis)
nonzero = hourly[hourly > 0]
ax.scatter(nonzero.index, nonzero.values, s=4, alpha=0.25,
           color="#2a6fdb", linewidths=0, label="Incidents in an hour")

# 30-day rolling mean as a line
ax.plot(trend.index, trend.values, color="#c2410c", linewidth=2,
        label="30-day rolling mean (incidents per hour)")

# Axis labels, title, formatting
ax.set_title("CCRB complaints: number of incidents per hour, "
             f"{hourly.index.min():%b %Y} - {hourly.index.max():%b %Y}")
ax.set_xlabel("Date and time of incident (hourly)")
ax.set_ylabel("Number of incidents in the hour")
ax.xaxis.set_major_locator(mdates.YearLocator(2))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.set_ylim(bottom=0)
ax.set_xlim(hourly.index.min(), hourly.index.max())
ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper right", frameon=False)

fig.tight_layout()
fig.savefig(OUTPUT_PNG, dpi=150)
print(f"Saved {OUTPUT_PNG}")
plt.show()
