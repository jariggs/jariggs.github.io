"""
Hourly time series analysis of CCRB complaints by received time.

Window: 2020-07-01 00:00 to 2025-06-30 23:59 (5 full years, 43,824 hours).
The unit of measure is the hour: the series is the number of complaints
received in each clock hour, with zero-filled hours where none arrived.

Usage:
    python hourly_analysis.py data/ccrb_complaints.csv
    python hourly_analysis.py data/ccrb_complaints.csv --start 2020-07-01 --end 2025-06-30

Outputs go to output/hourly/: figures (h01-h10), test results
(statistical_tests.csv, statistical_tests.txt) and summary tables.

Decompositions
  * Classical additive decomposition, period 24 (daily cycle)
  * STL, period 24
  * MSTL, periods 24 and 168 (daily and weekly cycles together)
Statistical tests
  * ADF and KPSS stationarity tests
  * Chi-square goodness of fit: are complaints spread evenly over the 24 hours?
  * Kruskal-Wallis: do hourly counts differ by hour of day?
  * Chi-square independence (with Cramer's V): is the hour-of-day profile the
    same across years, and across weekdays vs weekends?
  * Ljung-Box on MSTL residuals: is autocorrelation left after decomposition?
  * Seasonal and trend strength (Wang, Smith and Hyndman 2006)
  * Negative binomial regression of hourly counts on hour, weekday and month,
    with likelihood-ratio tests for each factor
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import MSTL, STL, seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss

from ccrb_timeseries import DAY_NAMES, has_clock_time, load_data

OUT = Path(__file__).parent / "output" / "hourly"
DATE_COL = "CCRB Received Date"
BLUE, RED, GREY = "#4C72B0", "#C44E52", "#888888"
sns.set_theme(style="whitegrid", context="notebook")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
# Build the hourly series
# --------------------------------------------------------------------------- #
def hourly_series(df: pd.DataFrame, start: str, end: str) -> tuple[pd.Series, dict]:
    t = df[DATE_COL].dropna()
    t = t[(t >= pd.Timestamp(start)) & (t < pd.Timestamp(end) + pd.Timedelta(days=1))]
    timed = t[has_clock_time(t)]
    idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    ts = timed.dt.floor("h").value_counts().reindex(idx, fill_value=0).sort_index()
    ts.name = "complaints"
    ts.index.name = "hour"
    info = {"complaints_in_window": len(t), "excluded_no_time": int(len(t) - len(timed)),
            "complaints_used": len(timed), "hours": len(ts),
            "hours_with_complaint_pct": round((ts > 0).mean() * 100, 1),
            "mean_per_hour": round(ts.mean(), 3), "var_per_hour": round(ts.var(), 3)}
    return ts, info


def features(ts: pd.Series) -> pd.DataFrame:
    f = ts.to_frame()
    f["hour_of_day"] = f.index.hour
    f["weekday"] = f.index.dayofweek
    f["is_weekend"] = f["weekday"] >= 5
    f["month"] = f.index.month
    f["year"] = f.index.year
    f["t"] = np.arange(len(f)) / (24 * 365.25)  # years since start, for a linear trend
    return f


# --------------------------------------------------------------------------- #
# Descriptive plots
# --------------------------------------------------------------------------- #
def plot_overview(ts: pd.Series):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    daily = ts.resample("D").sum()
    axes[0].plot(daily.index, daily, lw=0.5, color=GREY, label="Daily total")
    axes[0].plot(daily.index, daily.rolling(28, center=True).mean(), lw=2, color=RED, label="28-day mean")
    axes[0].set(title="Complaints received per day (from the hourly series)", ylabel="Complaints per day")
    axes[0].legend(frameon=False)
    wk = ts["2024-03-04":"2024-03-31"]  # four representative weeks
    axes[1].step(wk.index, wk.values, where="post", lw=1, color=BLUE)
    axes[1].set(title="Hourly series, four sample weeks (Mon 4 Mar - Sun 31 Mar 2024)",
                ylabel="Complaints per hour")
    save(fig, "h01_overview")


def plot_hour_profile(f: pd.DataFrame):
    g = f.groupby("hour_of_day")["complaints"]
    mean, se = g.mean(), g.sem()
    wd = f[~f["is_weekend"]].groupby("hour_of_day")["complaints"].mean()
    we = f[f["is_weekend"]].groupby("hour_of_day")["complaints"].mean()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(mean.index, mean, yerr=1.96 * se, color=BLUE, alpha=0.8, capsize=2, label="All days (95% CI)")
    ax.plot(wd.index, wd, color=RED, marker="o", ms=4, label="Weekdays")
    ax.plot(we.index, we, color="#55A868", marker="o", ms=4, label="Weekends")
    ax.set_xticks(range(24), [f"{h:02d}" for h in range(24)])
    ax.set(title="Average complaints received per hour of day", xlabel="Hour of day",
           ylabel="Mean complaints per hour")
    ax.legend(frameon=False)
    save(fig, "h02_hour_of_day_profile")


def plot_hour_by_year(f: pd.DataFrame):
    # Hours are split by July-June study year so each year is complete
    f = f.assign(study_year=np.where(f.index.month >= 7, f.index.year, f.index.year - 1))
    tab = f.groupby(["study_year", "hour_of_day"])["complaints"].sum().unstack()
    share = tab.div(tab.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(12, 5))
    for y, row in share.iterrows():
        ax.plot(row.index, row.values, marker="o", ms=3, label=f"Jul {y} - Jun {y + 1}")
    ax.set_xticks(range(24), [f"{h:02d}" for h in range(24)])
    ax.set(title="Share of each year's complaints by hour received", xlabel="Hour of day", ylabel="% of year")
    ax.legend(frameon=False)
    save(fig, "h03_hour_profile_by_year")
    return tab


def plot_heatmap(f: pd.DataFrame):
    tab = f.pivot_table(index="weekday", columns="hour_of_day", values="complaints", aggfunc="mean")
    tab.index = DAY_NAMES
    fig, ax = plt.subplots(figsize=(14, 4.5))
    sns.heatmap(tab, cmap="Blues", ax=ax, cbar_kws={"label": "Mean complaints per hour"})
    ax.grid(False)
    ax.set(title="Mean complaints per hour, by day of week and hour of day", xlabel="Hour of day", ylabel="")
    save(fig, "h04_heatmap_weekday_hour")


# --------------------------------------------------------------------------- #
# Decompositions
# --------------------------------------------------------------------------- #
def _decomp_figure(parts: dict[str, pd.Series], title: str, name: str, zoom: slice):
    """Two-column figure: full 5-year span (left) and four-week zoom (right)."""
    n = len(parts)
    fig, axes = plt.subplots(n, 2, figsize=(16, 2.3 * n), sharex="col",
                             gridspec_kw={"width_ratios": [2, 1]})
    for i, (label, s) in enumerate(parts.items()):
        for j, data in enumerate([s, s[zoom]]):
            ax = axes[i, j]
            if label == "Residual":
                ax.scatter(data.index, data.values, s=1 if j == 0 else 4, color=GREY, alpha=0.4 if j == 0 else 0.8)
                ax.axhline(0, color="#333", lw=0.8)
            else:
                ax.plot(data.index, data.values, lw=0.4 if j == 0 and "Season" in label or (j == 0 and label == "Observed") else 1,
                        color=BLUE if label != "Trend" else RED)
            if j == 0:
                ax.set_ylabel(label)
    axes[0, 0].set_title("Full window")
    axes[0, 1].set_title("Zoom: 4 weeks (Mar 2024)")
    for ax in axes[-1]:
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle(title, y=1.0, fontsize=14)
    fig.tight_layout()
    save(fig, name)


ZOOM = slice("2024-03-04", "2024-03-31 23:00")


def classical_decomposition(ts):
    r = seasonal_decompose(ts, model="additive", period=24)
    _decomp_figure({"Observed": ts, "Trend": r.trend, "Seasonal (24h)": r.seasonal, "Residual": r.resid},
                   "Classical additive decomposition, period = 24 hours", "h05_decomposition_classical", ZOOM)
    return r


def stl_decomposition(ts):
    r = STL(ts, period=24, robust=True).fit()
    _decomp_figure({"Observed": ts, "Trend": r.trend, "Seasonal (24h)": r.seasonal, "Residual": r.resid},
                   "STL decomposition, period = 24 hours (robust)", "h06_decomposition_stl", ZOOM)
    return r


def mstl_decomposition(ts):
    r = MSTL(ts, periods=(24, 168), stl_kwargs={"robust": True}).fit()
    _decomp_figure({"Observed": ts, "Trend": r.trend, "Seasonal (24h)": r.seasonal["seasonal_24"],
                    "Seasonal (168h, weekly)": r.seasonal["seasonal_168"], "Residual": r.resid},
                   "MSTL decomposition: daily (24h) and weekly (168h) cycles", "h07_decomposition_mstl", ZOOM)
    # Average shape of each seasonal component
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    d = r.seasonal["seasonal_24"].groupby(ts.index.hour).mean()
    axes[0].bar(d.index, d, color=BLUE)
    axes[0].set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    axes[0].set(title="Daily seasonal component (mean by hour)", xlabel="Hour of day", ylabel="Effect (complaints/hour)")
    wk_pos = ts.index.dayofweek * 24 + ts.index.hour
    w = r.seasonal["seasonal_168"].groupby(wk_pos).mean()
    axes[1].plot(w.index, w, color=BLUE)
    axes[1].set_xticks(range(0, 168, 24), DAY_NAMES)
    axes[1].axhline(0, color="#333", lw=0.8)
    axes[1].set(title="Weekly seasonal component (mean by hour of week)", ylabel="Effect (complaints/hour)")
    save(fig, "h08_seasonal_components")
    return r


def plot_acf_pacf(ts, resid):
    fig, axes = plt.subplots(2, 2, figsize=(15, 7))
    plot_acf(ts, lags=192, ax=axes[0, 0], markersize=2, title="ACF: hourly series (lags to 8 days)")
    plot_pacf(ts, lags=72, ax=axes[0, 1], method="ywm", markersize=2, title="PACF: hourly series (lags to 3 days)")
    plot_acf(resid, lags=192, ax=axes[1, 0], markersize=2, title="ACF: MSTL residuals")
    plot_pacf(resid, lags=72, ax=axes[1, 1], method="ywm", markersize=2, title="PACF: MSTL residuals")
    for ax in axes[:, 0]:
        for x in (24, 48, 72, 96, 120, 144, 168, 192):
            ax.axvline(x, color=RED, lw=0.5, ls=":")
    fig.tight_layout()
    save(fig, "h09_acf_pacf")


# --------------------------------------------------------------------------- #
# Statistical tests
# --------------------------------------------------------------------------- #
def strength(resid, component):
    """Wang, Smith & Hyndman strength: 1 - Var(R) / Var(R + component), floored at 0."""
    return max(0.0, 1 - np.var(resid) / np.var(resid + component))


def cramers_v(table):
    chi2 = stats.chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    return np.sqrt(chi2 / (n * (min(table.shape) - 1)))


def run_tests(ts, f, mstl, year_hour_tab):
    rows = []

    def add(test, question, statistic, p, conclusion, detail=""):
        rows.append({"test": test, "question": question, "statistic": statistic, "p_value": p,
                     "conclusion": conclusion, "detail": detail})

    # 1. Stationarity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(ts, maxlag=168, autolag="AIC")
        kp = kpss(ts, regression="c", nlags="auto")
        adf_d = adfuller(ts.resample("D").sum(), autolag="AIC")
        kp_d = kpss(ts.resample("D").sum(), regression="c", nlags="auto")
    add("ADF (hourly)", "Unit root? H0: non-stationary", adf[0], adf[1],
        "stationary" if adf[1] < 0.05 else "cannot reject unit root", f"lags used={adf[2]}")
    add("KPSS (hourly)", "Level-stationary? H0: stationary", kp[0], kp[1],
        "non-stationary (level shifts)" if kp[1] < 0.05 else "consistent with stationarity",
        "p-value is bounded to [0.01, 0.10] by the lookup table")
    add("ADF (daily totals)", "Unit root at daily scale? H0: non-stationary", adf_d[0], adf_d[1],
        "stationary" if adf_d[1] < 0.05 else "cannot reject unit root", f"lags used={adf_d[2]}")
    add("KPSS (daily totals)", "Level-stationary at daily scale? H0: stationary", kp_d[0], kp_d[1],
        "non-stationary (level shifts)" if kp_d[1] < 0.05 else "consistent with stationarity",
        "p-value is bounded to [0.01, 0.10] by the lookup table")

    # 2. Hour-of-day effects
    by_hour = f.groupby("hour_of_day")["complaints"].sum()
    gof = stats.chisquare(by_hour)
    add("Chi-square goodness of fit", "Are complaints spread evenly over the 24 hours?",
        gof.statistic, gof.pvalue, "not uniform" if gof.pvalue < 0.05 else "uniform", "df=23")
    kw = stats.kruskal(*[g.values for _, g in f.groupby("hour_of_day")["complaints"]])
    add("Kruskal-Wallis", "Do hourly counts differ by hour of day?", kw.statistic, kw.pvalue,
        "differ" if kw.pvalue < 0.05 else "no difference", "24 groups of 1,826 hours each")

    # 3. Is the hour profile stable?
    chi = stats.chi2_contingency(year_hour_tab)
    add("Chi-square independence: study year x hour", "Does the hour-of-day profile change across years?",
        chi[0], chi[1], "profile differs by year" if chi[1] < 0.05 else "profile stable",
        f"df={chi[2]}, Cramer's V={cramers_v(year_hour_tab):.3f}")
    wk_tab = f.groupby(["is_weekend", "hour_of_day"])["complaints"].sum().unstack()
    chi = stats.chi2_contingency(wk_tab)
    add("Chi-square independence: weekday/weekend x hour", "Do weekends have a different hour profile?",
        chi[0], chi[1], "profiles differ" if chi[1] < 0.05 else "same profile",
        f"df={chi[2]}, Cramer's V={cramers_v(wk_tab):.3f}")

    # 4. Seasonality strength and residual autocorrelation
    r = mstl.resid
    fs24 = strength(r, mstl.seasonal["seasonal_24"])
    fs168 = strength(r, mstl.seasonal["seasonal_168"])
    ft = strength(r, mstl.trend)
    add("Seasonal strength, daily (MSTL)", "How much variation does the 24h cycle explain? (0-1)", fs24, np.nan,
        "strong" if fs24 > 0.6 else "moderate" if fs24 > 0.3 else "weak")
    add("Seasonal strength, weekly (MSTL)", "How much variation does the 168h cycle explain? (0-1)", fs168, np.nan,
        "strong" if fs168 > 0.6 else "moderate" if fs168 > 0.3 else "weak")
    add("Trend strength (MSTL)", "How much variation does the trend explain? (0-1)", ft, np.nan,
        "strong" if ft > 0.6 else "moderate" if ft > 0.3 else "weak")
    lb = acorr_ljungbox(r, lags=[24, 168], return_df=True)
    for lag, row in lb.iterrows():
        add(f"Ljung-Box on MSTL residuals, lag {lag}", "Is autocorrelation left after decomposition?",
            row["lb_stat"], row["lb_pvalue"],
            "residual autocorrelation remains" if row["lb_pvalue"] < 0.05 else "residuals look like white noise")
    sh = stats.shapiro(r.sample(5000, random_state=0))
    add("Shapiro-Wilk on MSTL residuals (n=5,000 sample)", "Are residuals normal?", sh.statistic, sh.pvalue,
        "not normal" if sh.pvalue < 0.05 else "normal", "expected for sparse counts")

    # 5. Count model
    disp = ts.var() / ts.mean()
    add("Dispersion index (variance / mean)", "Poisson assumption? (1 = Poisson)", disp, np.nan,
        "overdispersed: use negative binomial" if disp > 1.5 else "close to Poisson")
    nb = negative_binomial_model(f)
    for name, lr, df_, p in nb["lr_tests"]:
        add(f"Neg. binomial LR test: {name}", f"Does {name} improve the model of hourly counts?", lr, p,
            "significant" if p < 0.05 else "not significant", f"df={df_}")

    out = pd.DataFrame(rows)
    return out, nb


def negative_binomial_model(f):
    """NB2 GLM: complaints ~ hour + weekday + month + linear trend, alpha from an ML fit."""
    full_formula = "complaints ~ C(hour_of_day) + C(weekday) + C(month) + t"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ml = smf.negativebinomial(full_formula, data=f).fit(disp=0, maxiter=200)
    alpha = ml.params["alpha"]
    fam = sm.families.NegativeBinomial(alpha=alpha)
    full = smf.glm(full_formula, data=f, family=fam).fit()
    terms = {"hour of day": "C(hour_of_day)", "day of week": "C(weekday)", "month": "C(month)", "trend": "t"}
    lr_tests = []
    for name, term in terms.items():
        reduced_formula = full_formula.replace(f" + {term}", "").replace(f"{term} + ", "")
        red = smf.glm(reduced_formula, data=f, family=fam).fit()
        lr = 2 * (full.llf - red.llf)
        df_ = int(full.df_model - red.df_model)
        lr_tests.append((name, lr, df_, stats.chi2.sf(lr, df_)))
    # Rate ratios relative to the reference level (hour 00, Monday, January)
    rr = pd.DataFrame({"rate_ratio": np.exp(full.params), "ci_low": np.exp(full.conf_int()[0]),
                       "ci_high": np.exp(full.conf_int()[1]), "p_value": full.pvalues})
    pseudo_r2 = 1 - full.deviance / full.null_deviance
    return {"model": full, "alpha": alpha, "rate_ratios": rr, "lr_tests": lr_tests,
            "pseudo_r2": pseudo_r2, "aic": full.aic}


def plot_model(f, nb):
    full = nb["model"]
    f = f.assign(fitted=full.fittedvalues)
    wk = f.loc[ZOOM]
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].step(wk.index, wk["complaints"], where="post", lw=0.8, color=GREY, label="Observed")
    axes[0].plot(wk.index, wk["fitted"], lw=1.5, color=RED, label="Negative binomial fit")
    axes[0].set(title="Observed vs fitted hourly complaints (4 weeks, Mar 2024)", ylabel="Complaints per hour")
    axes[0].legend(frameon=False)
    rr = nb["rate_ratios"]
    hrs = rr[rr.index.str.startswith("C(hour_of_day)")]
    h = [int(i.split("T.")[1].rstrip("]")) for i in hrs.index]
    axes[1].errorbar(h, hrs["rate_ratio"], yerr=[hrs["rate_ratio"] - hrs["ci_low"], hrs["ci_high"] - hrs["rate_ratio"]],
                     fmt="o", color=BLUE, capsize=2)
    axes[1].axhline(1, color="#333", lw=0.8)
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(24), [f"{x:02d}" for x in range(24)])
    axes[1].set(title="Rate ratio by hour vs midnight hour (00), adjusted for weekday, month and trend; 95% CI",
                xlabel="Hour of day", ylabel="Rate ratio (log scale)")
    fig.tight_layout()
    save(fig, "h10_negative_binomial")


# --------------------------------------------------------------------------- #
def main(path, start, end):
    df = load_data(path)
    ts, info = hourly_series(df, start, end)
    print("Series:", info)
    f = features(ts)

    plot_overview(ts)
    plot_hour_profile(f)
    year_hour_tab = plot_hour_by_year(f)
    plot_heatmap(f)

    classical_decomposition(ts)
    stl_decomposition(ts)
    mstl = mstl_decomposition(ts)
    plot_acf_pacf(ts, mstl.resid)

    tests, nb = run_tests(ts, f, mstl, year_hour_tab)
    plot_model(f, nb)

    OUT.mkdir(parents=True, exist_ok=True)
    tests.to_csv(OUT / "statistical_tests.csv", index=False)
    nb["rate_ratios"].to_csv(OUT / "negative_binomial_rate_ratios.csv")
    f.groupby("hour_of_day")["complaints"].agg(["sum", "mean", "std", "max"]).to_csv(OUT / "hour_of_day_summary.csv")
    ts.to_csv(OUT / "hourly_series.csv")

    pd.set_option("display.width", 200, "display.max_colwidth", 60)
    report = [f"Window {start} to {end}", f"Series: {info}", "",
              tests.to_string(index=False, float_format=lambda x: f"{x:.4g}"), "",
              f"Negative binomial: alpha={nb['alpha']:.3f}, deviance pseudo-R2={nb['pseudo_r2']:.3f}, AIC={nb['aic']:.0f}"]
    (OUT / "statistical_tests.txt").write_text("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--start", default="2020-07-01")
    p.add_argument("--end", default="2025-06-30")
    a = p.parse_args()
    main(a.csv, a.start, a.end)
