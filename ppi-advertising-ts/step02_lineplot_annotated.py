"""
Step 2: Line plot of the PPI for Advertising Agencies, annotated with the
features noted in Step 1 (step jumps, stall, 2020 drop, 2021-2022 break).
"""

# --- 1. Import libraries ------------------------------------------------------
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- 2. Load the data (same as Step 1) ----------------------------------------
df = pd.read_csv(
    "data/PCU541810541810.csv",
    parse_dates=["observation_date"],
    index_col="observation_date",
).rename(columns={"PCU541810541810": "ppi"}).asfreq("MS")

ts = pd.Timestamp                     # short alias for building dates

# --- 3. Line plot -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(df.index, df["ppi"], color="#2a6f97", linewidth=1.6, label="PPI")

# --- 4. Linear trend line -----------------------------------------------------
# Average growth: (last / first) ** (1 / years) - 1
years = (df.index[-1] - df.index[0]).days / 365.25
cagr = (df["ppi"].iloc[-1] / df["ppi"].iloc[0]) ** (1 / years) - 1
ax.plot([df.index[0], df.index[-1]], [df["ppi"].iloc[0], df["ppi"].iloc[-1]],
        color="grey", linestyle="--", linewidth=1,
        label=f"Start-to-end trend (~{cagr:.1%} per year)")

# --- 5. Shaded period: 2007-2011 stall ----------------------------------------
ax.axvspan(ts("2007-01-01"), ts("2011-12-01"), color="#f2c14e", alpha=0.25,
           label="2007-2011 stall (dip in 2009)")

# --- 6. Shaded period: 2020 decline (Jan-Jul 2020) ----------------------------
ax.axvspan(ts("2020-01-01"), ts("2020-08-01"), color="#e76f51", alpha=0.25,
           label="2020 decline")

# --- 7. Vertical line: possible methodology change (Jul 2021) -----------------
ax.axvline(ts("2021-07-01"), color="#6a4c93", linestyle=":", linewidth=1.4,
           label="Jul 2021: values gain 3 decimals")

# --- 8. Point annotations -----------------------------------------------------
# Each entry: (date, label, text offset in points (x, y))
points = [
    ("2000-10-01", "Oct 2000 jump",        (-75, 25)),
    ("2009-10-01", "2009 dip",             (0, -35)),
    ("2014-01-01", "Jan 2014 jump",        (-80, 20)),
    ("2014-10-01", "Oct 2014 jump",        (25, -45)),
    ("2020-01-01", "Jan 2020 drop (-1.6%)", (-120, 20)),
    ("2021-10-01", "Oct 2021 low (134.95)", (15, -30)),
    ("2022-06-01", "Mid-2022 ~149",        (-95, 15)),
]
for date, text, offset in points:
    d = ts(date)
    y = df.loc[d, "ppi"]
    ax.scatter(d, y, color="#d62828", s=30, zorder=3)           # mark the point
    ax.annotate(text, xy=(d, y), xytext=offset, textcoords="offset points",
                fontsize=8.5, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8))

# --- 9. Formatting ------------------------------------------------------------
ax.set_title("Producer Price Index: Advertising Agencies, with Key Features (Jun 1995 - Oct 2026)")
ax.set_xlabel("Date")
ax.set_ylabel("Index (Jun 1995 = 100)")
ax.xaxis.set_major_locator(mdates.YearLocator(5))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)

fig.tight_layout()
fig.savefig("figures/fig02_lineplot_annotated.png", dpi=200)
plt.show()
