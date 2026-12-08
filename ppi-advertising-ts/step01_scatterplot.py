"""
Step 1: Load the PPI data for Advertising Agencies and create a scatterplot.

Data source : U.S. Bureau of Labor Statistics, Producer Price Index by Industry:
              Advertising Agencies (series PCU541810541810), via FRED.
Frequency   : Monthly, June 1995 - October 2026
Base period : June 1995 = 100
"""

# --- 1. Import libraries ------------------------------------------------------
import pandas as pd                    # data loading and time-series indexing
import matplotlib.pyplot as plt        # plotting
import matplotlib.dates as mdates      # date formatting on the x-axis

# --- 2. Load the data ---------------------------------------------------------
# parse_dates converts the text dates into pandas Timestamps;
# index_col makes the date column the DataFrame index (a DatetimeIndex),
# which is what most Python time-series tools (statsmodels, pmdarima, etc.) expect.
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
)

# Give the value column a readable name.
df = df.rename(columns={"PCU541810541810": "ppi"})

# Declare the frequency explicitly as month-start ("MS").
# This lets later models know the spacing between observations.
df = df.asfreq("MS")

# --- 3. Quick data checks -----------------------------------------------------
print(df.head())                                  # first rows
print(df.tail())                                  # last rows
print(f"Observations : {len(df)}")
print(f"Date range   : {df.index.min():%Y-%m} to {df.index.max():%Y-%m}")
print(f"Missing      : {df['ppi'].isna().sum()}")  # gaps would show as NaN after asfreq
print(df["ppi"].describe())                       # summary statistics

# --- 4. Scatterplot -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.5))

# Each point is one monthly observation: x = date, y = index value.
ax.scatter(df.index, df["ppi"], s=10, color="#2a6f97", alpha=0.8)

ax.set_title("Producer Price Index: Advertising Agencies (Monthly, Jun 1995 - Oct 2026)")
ax.set_xlabel("Date")
ax.set_ylabel("Index (Jun 1995 = 100)")

# Show a tick every 5 years so the axis stays readable.
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig("figures/fig01_scatterplot.png", dpi=200)   # save for the report
plt.show()
