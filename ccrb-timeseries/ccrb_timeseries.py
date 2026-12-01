"""
CCRB Complaints Against Police - time series analysis toolkit.

Source: NYC Open Data, "Civilian Complaint Review Board: Complaints Against
Police Officers" (dataset id 2mby-ccnw).

Usage (command line):
    python ccrb_timeseries.py data/ccrb_complaints.csv
    python ccrb_timeseries.py data/ccrb_complaints.csv --date-col "Incident Date" --freq MS

Usage (notebook / interactive):
    from ccrb_timeseries import *
    df = load_data("data/ccrb_complaints.csv")
    ts = build_series(df, date_col="Incident Date", freq="MS")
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
PERIOD_FOR_FREQ = {"D": 7, "W": 52, "W-SUN": 52, "MS": 12, "ME": 12, "M": 12, "QS": 4, "QE": 4}


# --------------------------------------------------------------------------- #
# 1. Load and inspect
# --------------------------------------------------------------------------- #
def load_data(path: str | Path) -> pd.DataFrame:
    """Read the CSV, tidy column names, and parse every date-like column."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for col in df.columns:
        if "date" in col.lower() or col.lower().endswith(("_dt", "time")):
            df[col] = pd.to_datetime(df[col], errors="coerce")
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
    return list(df.select_dtypes("datetime").columns)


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
    if date_col is None:
        if not date_cols:
            raise SystemExit("No date columns detected; pass --date-col.")
        date_col = date_cols[0]
        print(f"Using date column: {date_col!r} (others: {date_cols[1:]})")

    ts = build_series(df, date_col, freq=freq, start=start, end=end, id_col=id_col)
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
        plot_grouped(build_grouped_series(df, date_col, group_col, freq),
                     title=f"Complaints by {group_col}")
    interactive_line(ts, str(OUTPUT_DIR / "interactive_line.html"))
    ts.to_csv(OUTPUT_DIR / "series.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--date-col", help="date column to index on (default: first detected)")
    p.add_argument("--freq", default="MS", help="D, W, MS (monthly, default), QS")
    p.add_argument("--start", help="first date to include, e.g. 2000-01-01")
    p.add_argument("--end", help="last date to include")
    p.add_argument("--group-col", help="category column to split by, e.g. borough")
    p.add_argument("--id-col", help="count distinct values of this ID column instead of rows")
    a = p.parse_args()
    run(a.csv, a.date_col, a.freq, a.start, a.end, a.group_col, a.id_col)
