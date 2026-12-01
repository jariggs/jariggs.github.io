"""
CCRB Complaints Against Police - time series analysis toolkit.

Source: NYC Open Data, "Civilian Complaint Review Board: Complaints Against
Police Officers" (dataset id 2mby-ccnw).

Usage (command line):
    python ccrb_timeseries.py data/ccrb_complaints.csv
    python ccrb_timeseries.py data/ccrb_complaints.csv --group-col "Borough Of Incident Occurrence"
    python ccrb_timeseries.py data/ccrb_complaints.csv --date-col "Incident Date" --freq QS

Data notes (export dated 2026-11-29, 143,019 rows, one row per complaint):
  * Only CLOSED complaints are published, and investigations take months
    (median ~125 days, 95% within ~500 days). Recent periods are therefore
    undercounted; the default window ends 2025-06-30 for that reason.
  * "CCRB Received Date" is complete and starts 2000-01; it is the default
    time index. "Incident Date" is ~1.9% unusable (blank, or year-only values
    such as "2023-__-__") and has stray pre-2000 dates.

Usage (notebook / interactive):
    from ccrb_timeseries import *
    df = load_data("data/ccrb_complaints.csv")
    ts = build_series(df, date_col="CCRB Received Date", freq="MS", end="2025-06-30")
    plot_decomposition(ts)

Each step writes its figure to the output/ folder so the analysis can be
reproduced end to end.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output; remove this line when working in Jupyter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import adfuller

OUTPUT_DIR = Path(__file__).parent / "output"
sns.set_theme(style="whitegrid", context="notebook")

# Seasonal period that matches each resampling frequency
# Column formats in the NYC Open Data CSV export
DATE_FORMATS = {
    "Incident Date": "%Y-%m-%d",
    "CCRB Received Date": "%m/%d/%Y %I:%M:%S %p",
    "Close Date": "%m/%d/%Y %I:%M:%S %p",
    "As Of Date": "%Y%m%d",
}
DEFAULT_DATE_COL = "CCRB Received Date"
DEFAULT_START = "2000-01-01"
DEFAULT_END = "2025-06-30"  # later months still have many open (unpublished) cases

PERIOD_FOR_FREQ = {"D": 7, "W": 52, "W-SUN": 52, "MS": 12, "ME": 12, "M": 12, "QS": 4, "QE": 4}


# --------------------------------------------------------------------------- #
# 1. Load and inspect
# --------------------------------------------------------------------------- #
def load_data(path: str | Path) -> pd.DataFrame:
    """Read the CSV, tidy column names, and parse the date columns."""
    df = pd.read_csv(path, low_memory=False, dtype={"Precinct Of Incident Occurrence": "string"})
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if col in DATE_FORMATS:
            df[col] = pd.to_datetime(df[col].astype("string"), format=DATE_FORMATS[col], errors="coerce")
        elif "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if {"CCRB Received Date", "Close Date"} <= set(df.columns):
        df["Days To Close"] = (df["Close Date"] - df["CCRB Received Date"]).dt.days
    if {"Incident Date", "CCRB Received Date"} <= set(df.columns):
        df["Days To Report"] = (df["CCRB Received Date"].dt.normalize() - df["Incident Date"]).dt.days
    return df


def describe_data(df: pd.DataFrame) -> pd.DataFrame:
    """Print a quick profile and return a per-column summary table."""
    print(f"Rows: {len(df):,}   Columns: {df.shape[1]}")
    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null": df.notna().sum(),
            "pct_missing": (df.isna().mean() * 100).round(1),
            "n_unique": df.nunique(),
        }
    )
    print(summary.to_string())
    for col in df.select_dtypes("datetime").columns:
        print(f"{col}: {df[col].min()} -> {df[col].max()}")
    return summary


def find_date_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.select_dtypes("datetime").columns if c != "As Of Date"]


# --------------------------------------------------------------------------- #
# 2. Build time series
# --------------------------------------------------------------------------- #
def build_series(
    df: pd.DataFrame,
    date_col: str,
    freq: str = "MS",
    start: str | None = None,
    end: str | None = None,
    id_col: str | None = None,
) -> pd.Series:
    """Count complaints per period.

    freq: 'D' daily, 'W' weekly, 'MS' monthly, 'QS' quarterly.
    id_col: if given, count distinct IDs (e.g. one complaint can have
            several allegation rows); otherwise count rows.
    """
    d = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    if start:
        d = d.loc[start:]
    if end:
        d = d.loc[:end]
    grouper = d.resample(freq)
    ts = grouper[id_col].nunique() if id_col else grouper.size()
    ts.name = "complaints"
    return ts.asfreq(freq, fill_value=0)


def build_grouped_series(
    df: pd.DataFrame, date_col: str, group_col: str, freq: str = "MS", top_n: int = 6
) -> pd.DataFrame:
    """Wide table: one column per category (e.g. borough), counts per period."""
    d = df.dropna(subset=[date_col])
    top = d[group_col].value_counts().head(top_n).index
    d = d[d[group_col].isin(top)]
    return (
        d.groupby([pd.Grouper(key=date_col, freq=freq), group_col])
        .size()
        .unstack(fill_value=0)
    )


# --------------------------------------------------------------------------- #
# 3. Visualizations
# --------------------------------------------------------------------------- #
def _save(fig: plt.Figure, name: str) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
    return path


def plot_line(ts: pd.Series, title: str = "Complaints over time", rolling: int | None = 12):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(ts.index, ts.values, lw=1, color="#4C72B0", label="Count")
    if rolling:
        ax.plot(ts.index, ts.rolling(rolling, center=True).mean(), lw=2.5,
                color="#C44E52", label=f"{rolling}-period rolling mean")
    ax.set(title=title, xlabel="", ylabel="Complaints")
    ax.legend(frameon=False)
    return _save(fig, "01_line")


def plot_scatter(ts: pd.Series, title: str = "Complaints per period with linear trend"):
    """Time-indexed scatterplot with an OLS trend line."""
    frame = pd.DataFrame({"date": ts.index, "complaints": ts.values})
    frame["t"] = np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.regplot(data=frame, x="t", y="complaints", ax=ax,
                scatter_kws={"s": 18, "alpha": 0.7}, line_kws={"color": "#C44E52"})
    ticks = np.linspace(0, len(frame) - 1, min(10, len(frame))).astype(int)
    ax.set_xticks(ticks, frame["date"].iloc[ticks].dt.strftime("%Y-%m"), rotation=45)
    ax.set(title=title, xlabel="", ylabel="Complaints")
    return _save(fig, "02_scatter_trend")


def plot_lag_scatter(ts: pd.Series, lag: int = 1):
    """Scatter of y(t) vs y(t-lag): a visual check of autocorrelation."""
    fig, ax = plt.subplots(figsize=(6, 6))
    pd.plotting.lag_plot(ts, lag=lag, ax=ax, alpha=0.6)
    ax.set_title(f"Lag-{lag} scatterplot")
    return _save(fig, f"03_lag{lag}_scatter")


def plot_seasonal_profile(ts: pd.Series):
    """Boxplot by calendar month to show within-year seasonality."""
    frame = pd.DataFrame({"complaints": ts.values, "month": ts.index.month})
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=frame, x="month", y="complaints", ax=ax, color="#8DA0CB")
    ax.set(title="Seasonal profile by month", xlabel="Month", ylabel="Complaints")
    return _save(fig, "04_seasonal_profile")


def plot_decomposition(ts: pd.Series, period: int | None = None, model: str = "additive"):
    """Classical decomposition into trend, seasonal, and residual."""
    period = period or PERIOD_FOR_FREQ.get(ts.index.freqstr, 12)
    result = seasonal_decompose(ts, model=model, period=period)
    fig = result.plot()
    fig.set_size_inches(12, 9)
    fig.suptitle(f"Classical {model} decomposition (period={period})", y=1.01)
    _save(fig, f"05_decomposition_{model}")
    return result


def plot_stl(ts: pd.Series, period: int | None = None, robust: bool = True):
    """STL decomposition: more robust to outliers and changing seasonality."""
    period = period or PERIOD_FOR_FREQ.get(ts.index.freqstr, 12)
    result = STL(ts, period=period, robust=robust).fit()
    fig = result.plot()
    fig.set_size_inches(12, 9)
    fig.suptitle(f"STL decomposition (period={period}, robust={robust})", y=1.01)
    _save(fig, "06_stl")
    return result


def plot_acf_pacf(ts: pd.Series, lags: int = 36):
    lags = min(lags, len(ts) // 2 - 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    plot_acf(ts, lags=lags, ax=axes[0])
    plot_pacf(ts, lags=lags, ax=axes[1], method="ywm")
    return _save(fig, "07_acf_pacf")


def plot_completeness(df: pd.DataFrame, date_col: str, cutoff: str | None):
    """Full monthly series plus time-to-close, to show where recent data is incomplete.

    Only closed complaints are published, so months near the export date are
    missing every case still under investigation.
    """
    monthly = df.dropna(subset=[date_col]).set_index(date_col).resample("MS").size()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].plot(monthly.index, monthly.values, lw=1, color="#4C72B0")
    if cutoff:
        axes[0].axvline(pd.Timestamp(cutoff), color="#C44E52", ls="--", lw=1.5)
        axes[0].axvspan(pd.Timestamp(cutoff), monthly.index.max(), color="#C44E52", alpha=0.1)
        axes[0].text(pd.Timestamp(cutoff), monthly.max(), "excluded: many\ncases still open  ",
                     color="#C44E52", va="top", ha="right", fontsize=9)
    axes[0].set(title=f"All complaints per month by {date_col}", ylabel="Complaints")
    days = df["Days To Close"].clip(upper=1000)
    axes[1].hist(days, bins=50, color="#8DA0CB")
    for q, ls in [(0.5, "-"), (0.95, "--")]:
        v = df["Days To Close"].quantile(q)
        axes[1].axvline(v, color="#333", ls=ls, lw=1, label=f"{int(q*100)}th pct: {v:.0f} days")
    axes[1].set(title="Days from receipt to close", xlabel="Days (capped at 1000)", ylabel="Complaints")
    axes[1].legend(frameon=False)
    return _save(fig, "00_data_completeness")


def plot_grouped(wide: pd.DataFrame, title: str = "Complaints by category"):
    fig, ax = plt.subplots(figsize=(12, 5))
    wide.plot(ax=ax, lw=1.5)
    ax.set(title=title, xlabel="", ylabel="Complaints")
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    return _save(fig, "08_grouped")


def interactive_line(ts: pd.Series, path: str = "output/interactive_line.html"):
    """Optional plotly chart for exploring the series in a browser."""
    import plotly.express as px

    fig = px.line(ts.reset_index(), x=ts.index.name or "index", y=ts.name,
                  title="Complaints over time (interactive)")
    Path(path).parent.mkdir(exist_ok=True)
    fig.write_html(path)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
# 3b. Calendar patterns: time of day, day of week, month, year
# --------------------------------------------------------------------------- #
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def has_clock_time(ts: pd.Series) -> pd.Series:
    """False where a timestamp is exactly 00:00:00, i.e. a date entered without a time.

    About 21% of CCRB received dates (nearly all before 2017) are date-only, so
    they are excluded from time-of-day views but kept for day/month/year.
    """
    return ~((ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0))


def calendar_tables(df: pd.DataFrame, date_col: str, start: str, end: str) -> dict[str, pd.DataFrame]:
    """Summary tables of complaint counts by hour, weekday, month and year."""
    d = df.loc[df[date_col].between(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1),
                                    inclusive="left"), date_col]
    timed = d[has_clock_time(d)]

    hour = timed.dt.hour.value_counts().reindex(range(24), fill_value=0).rename("complaints").to_frame()
    hour["pct"] = (hour["complaints"] / hour["complaints"].sum() * 100).round(2)

    # Average per calendar day, counting days with zero complaints
    daily = d.dt.normalize().value_counts().reindex(
        pd.date_range(d.min().normalize(), d.max().normalize(), freq="D"), fill_value=0)
    weekday = daily.groupby(daily.index.dayofweek).agg(["sum", "mean", "count"])
    weekday.columns = ["complaints", "avg_per_day", "n_days"]
    weekday.index = DAY_NAMES

    # Average per month-of-year (the window may cover some months more often than others)
    monthly = d.dt.to_period("M").value_counts().reindex(
        pd.period_range(d.min(), d.max(), freq="M"), fill_value=0)
    month = monthly.groupby(monthly.index.month).agg(["sum", "mean", "median", "count"])
    month.columns = ["complaints", "avg_per_month", "median_per_month", "n_months"]
    month.index = MONTH_NAMES

    year = d.dt.year.value_counts().sort_index().rename("complaints").to_frame()
    months_covered = monthly.groupby(monthly.index.year).size()
    year["months_covered"] = months_covered
    year["full_year"] = year["months_covered"] == 12
    year["pct_change"] = year["complaints"].where(year["full_year"]).pct_change(fill_method=None).mul(100).round(1)

    dow_hour = pd.crosstab(timed.dt.dayofweek, timed.dt.hour).reindex(
        index=range(7), columns=range(24), fill_value=0)
    dow_hour.index = DAY_NAMES
    year_month = pd.crosstab(d.dt.year, d.dt.month).reindex(columns=range(1, 13), fill_value=0)
    year_month.columns = MONTH_NAMES

    n_untimed = int((~has_clock_time(d)).sum())
    print(f"Calendar window {start} to {end}: {len(d):,} complaints; "
          f"{n_untimed:,} ({n_untimed / len(d):.1%}) have no time of day and are left out of hour views")
    return {"hour": hour, "weekday": weekday, "month": month, "year": year,
            "dow_hour": dow_hour, "year_month": year_month, "n_untimed": n_untimed}


def plot_calendar_patterns(tables: dict, date_col: str = "CCRB Received Date") -> None:
    blue, red = "#4C72B0", "#C44E52"

    # Time of day
    h = tables["hour"]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(h.index, h["complaints"], color=blue)
    ax.set_xticks(range(24), [f"{x:02d}" for x in range(24)])
    ax.set(title=f"Complaints by hour received ({date_col})", xlabel="Hour of day (24h)",
           ylabel="Complaints")
    ax.text(0.99, 0.95, f"{tables['n_untimed']:,} date-only records excluded",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color="#555")
    _save(fig, "09_hour_of_day")

    # Day of week
    w = tables["weekday"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(w.index, w["avg_per_day"], color=[blue] * 5 + [red] * 2)
    for i, v in enumerate(w["avg_per_day"]):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Average complaints received per day, by day of week", ylabel="Complaints per day")
    _save(fig, "10_day_of_week")

    # Month of year
    m = tables["month"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(m.index, m["avg_per_month"], color=blue)
    ax.axhline(m["avg_per_month"].mean(), color="#333", ls="--", lw=1, label="Overall monthly mean")
    ax.set(title="Average complaints received per month of year", ylabel="Complaints per month")
    ax.legend(frameon=False, loc="lower right")
    _save(fig, "11_month_of_year")

    # Year
    y = tables["year"]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    full = y[y["full_year"]]
    ax.bar(full.index, full["complaints"], color=blue, label="Full year")
    part = y[~y["full_year"]]
    if len(part):
        ax.bar(part.index, part["complaints"], color="#BBBBBB",
               label=f"Partial year ({', '.join(f'{i}: {n} mo' for i, n in part['months_covered'].items())})")
    ax.set(title="Complaints received per year", ylabel="Complaints")
    ax.legend(frameon=False)
    _save(fig, "12_year")

    # Day of week x hour heatmap
    fig, ax = plt.subplots(figsize=(14, 4.5))
    sns.heatmap(tables["dow_hour"], cmap="Blues", ax=ax, cbar_kws={"label": "Complaints"})
    ax.grid(False)
    ax.set(title="Complaints by day of week and hour received (timed records only)",
           xlabel="Hour of day", ylabel="")
    _save(fig, "13_heatmap_dow_hour")

    # Year x month heatmap
    fig, ax = plt.subplots(figsize=(10, 9))
    ym = tables["year_month"].astype(float)
    sns.heatmap(ym.where(ym > 0), cmap="Blues", ax=ax, cbar_kws={"label": "Complaints"})
    ax.grid(False)
    ax.set(title="Complaints by year and month received (blank = outside window)", xlabel="", ylabel="")
    _save(fig, "14_heatmap_year_month")


def save_calendar_tables(tables: dict) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name in ["hour", "weekday", "month", "year", "dow_hour", "year_month"]:
        tables[name].to_csv(OUTPUT_DIR / f"table_{name}.csv")
    print(f"saved calendar tables to {OUTPUT_DIR}/table_*.csv")


# --------------------------------------------------------------------------- #
# 4. Statistics
# --------------------------------------------------------------------------- #
def stationarity_test(ts: pd.Series) -> dict:
    """Augmented Dickey-Fuller test. p < 0.05 suggests the series is stationary."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # statsmodels return-type change notice
        res = adfuller(ts.dropna(), autolag="AIC")
    stat, p, lags, nobs, crit = res[:5]
    out = {"adf_stat": float(stat), "p_value": float(p), "lags_used": lags, "n_obs": nobs,
           **{f"crit_{k}": float(v) for k, v in crit.items()}}
    print("ADF test:", {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()})
    return out


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def run(path: str, date_col: str | None, freq: str, start: str | None, end: str | None,
        group_col: str | None, id_col: str | None):
    df = load_data(path)
    describe_data(df)

    date_cols = find_date_columns(df)
    if date_col is None and DEFAULT_DATE_COL in df.columns:
        date_col = DEFAULT_DATE_COL
        print(f"Using date column: {date_col!r}")
    if date_col is None:
        if not date_cols:
            raise SystemExit("No date columns detected; pass --date-col.")
        date_col = date_cols[0]
        print(f"Using date column: {date_col!r} (others: {date_cols[1:]})")

    if "Days To Close" in df.columns:
        plot_completeness(df, date_col, end)

    ts = build_series(df, date_col, freq=freq, start=start, end=end, id_col=id_col)
    print(f"Window: {ts.index.min():%Y-%m} to {ts.index.max():%Y-%m}, {len(ts)} periods")
    print(ts.describe())

    plot_line(ts)
    plot_scatter(ts)
    plot_lag_scatter(ts)
    if freq in ("MS", "ME", "M"):
        plot_seasonal_profile(ts)
    if len(ts) >= 2 * PERIOD_FOR_FREQ.get(freq, 12):
        plot_decomposition(ts)
        plot_stl(ts)
    plot_acf_pacf(ts)
    stationarity_test(ts)
    if group_col:
        in_window = df[df[date_col].between(start or "1900", end or "2100")]
        plot_grouped(build_grouped_series(in_window, date_col, group_col, freq),
                     title=f"Complaints by {group_col}")
    if has_clock_time(df[date_col].dropna()).any():
        tables = calendar_tables(df, date_col, start or DEFAULT_START, end or DEFAULT_END)
        for name in ["hour", "weekday", "month", "year"]:
            print(f"\n--- by {name} ---\n{tables[name].to_string()}")
        plot_calendar_patterns(tables, date_col)
        save_calendar_tables(tables)
    interactive_line(ts, str(OUTPUT_DIR / "interactive_line.html"))
    ts.to_csv(OUTPUT_DIR / "series.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--date-col", help=f"date column to index on (default: {DEFAULT_DATE_COL!r})")
    p.add_argument("--freq", default="MS", help="D, W, MS (monthly, default), QS")
    p.add_argument("--start", default=DEFAULT_START, help=f"first date to include (default {DEFAULT_START})")
    p.add_argument("--end", default=DEFAULT_END, help=f"last date to include (default {DEFAULT_END})")
    p.add_argument("--group-col", help="category column to split by, e.g. borough")
    p.add_argument("--id-col", help="count distinct values of this ID column instead of rows")
    a = p.parse_args()
    run(a.csv, a.date_col, a.freq, a.start, a.end, a.group_col, a.id_col)
