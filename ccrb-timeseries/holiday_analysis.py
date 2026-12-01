"""
Holiday effects on CCRB complaints.

Two questions:
  1. Intake (CCRB Received Date): do complaints received drop on holidays,
     when city offices are closed, and is the lost volume made up afterwards?
  2. Incidents (Incident Date): do more or fewer incidents that lead to a
     complaint happen on holidays and holiday-season days?

Holiday calendar: the `holidays` package, US federal + New York State, with
weekend holidays moved to their observed weekday. "Closure days" are the 13
NYC government holidays: New Year's Day, MLK Day, Lincoln's Birthday,
Washington's Birthday, Memorial Day, Juneteenth, Independence Day, Labor Day,
Columbus Day, Election Day, Veterans Day, Thanksgiving, Christmas.
Christmas Eve, New Year's Eve and the day after Thanksgiving are normal
workdays but are tracked separately as informal holiday days.

Methods
  * Daily counts modelled with a negative binomial GLM:
        count ~ weekday + month + year + holiday terms
    Each holiday term's rate ratio = complaints on that day relative to an
    ordinary day of the same weekday, month and year. Likelihood-ratio tests
    check whether holiday terms improve the model.
  * Event study: observed / expected complaints for each day from 7 days
    before to 7 days after a weekday holiday, with expected values from a
    model fit on days away from any holiday; 95% CI by bootstrapping events.
  * Displacement: complaints in the whole week containing a holiday vs
    expected, i.e. is volume lost or only shifted?
  * Mann-Whitney U: holiday counts vs ordinary days of the same weekday.
  * Hour-of-day profile on holidays vs ordinary weekdays and weekends.

Usage:
    python holiday_analysis.py data/ccrb_complaints.csv                      # Jul 2020 - Jun 2025
    python holiday_analysis.py data/ccrb_complaints.csv --start 2000-01-01   # robustness check
Outputs go to output/holidays_<start>_<end>/.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from ccrb_timeseries import DAY_NAMES, has_clock_time, load_data

BLUE, RED, GREEN, GREY = "#4C72B0", "#C44E52", "#55A868", "#888888"
sns.set_theme(style="whitegrid", context="notebook")

NYC_CLOSURE_HOLIDAYS = [
    "New Year's Day", "Martin Luther King Jr. Day", "Lincoln's Birthday", "Washington's Birthday",
    "Memorial Day", "Juneteenth National Independence Day", "Independence Day", "Labor Day",
    "Columbus Day", "Election Day", "Veterans Day", "Thanksgiving Day", "Christmas Day",
]
SHORT = {"Martin Luther King Jr. Day": "MLK Day", "Juneteenth National Independence Day": "Juneteenth",
         "Washington's Birthday": "Presidents' Day", "Lincoln's Birthday": "Lincoln's Bday"}
INFORMAL = ["Christmas Eve", "New Year's Eve", "Day after Thanksgiving"]


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def holiday_calendar(start: str, end: str) -> pd.DataFrame:
    """One row per calendar day with holiday flags and names."""
    days = pd.date_range(start, end, freq="D")
    cal = holidays.country_holidays("US", subdiv="NY", years=range(days.year.min(), days.year.max() + 2),
                                    observed=True)
    actual, observed = {}, {}
    for d, name in cal.items():
        for part in name.split("; "):
            base = part.replace(" (observed)", "")
            if base not in NYC_CLOSURE_HOLIDAYS:
                continue
            ts = pd.Timestamp(d)
            if "(observed)" in part:
                observed[ts] = base
            else:
                actual[ts] = base
                if ts.dayofweek < 5:
                    observed[ts] = base

    out = pd.DataFrame(index=days)
    out["weekday"] = days.dayofweek
    out["closure_name"] = pd.Series(observed).reindex(days)          # office closed (weekday)
    out["holiday_name"] = pd.Series(actual).reindex(days)            # the holiday itself, any weekday
    out["closure"] = out["closure_name"].notna()
    out["business_day"] = (out["weekday"] < 5) & ~out["closure"]

    # Informal holiday-season workdays
    informal = pd.Series(pd.NA, index=days, dtype="object")
    informal[(days.month == 12) & (days.day == 24)] = "Christmas Eve"
    informal[(days.month == 12) & (days.day == 31)] = "New Year's Eve"
    thanks = out.index[out["holiday_name"] == "Thanksgiving Day"]
    informal[informal.index.isin(thanks + pd.Timedelta(days=1))] = "Day after Thanksgiving"
    out["informal_name"] = informal

    # Business day immediately before / after a weekday closure
    bd = out.index[out["business_day"]]
    out["after_closure"] = False
    out["before_closure"] = False
    for d in out.index[out["closure"]]:
        nxt, prv = bd[bd > d], bd[bd < d]
        if len(nxt):
            out.loc[nxt[0], "after_closure"] = True
        if len(prv):
            out.loc[prv[-1], "before_closure"] = True
    return out


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def fit_nb(formula: str, data: pd.DataFrame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alpha = smf.negativebinomial(formula, data=data).fit(disp=0, maxiter=300).params["alpha"]
        model = smf.glm(formula, data=data, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
    return model, alpha


def lr_test(full, reduced):
    lr = 2 * (full.llf - reduced.llf)
    df_ = int(round(full.df_model - reduced.df_model))
    return lr, df_, stats.chi2.sf(lr, df_)


def rate_ratio_table(model, prefix: str) -> pd.DataFrame:
    p = model.params[model.params.index.str.startswith(prefix)]
    ci = model.conf_int().loc[p.index]
    out = pd.DataFrame({"rate_ratio": np.exp(p), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
                        "p_value": model.pvalues[p.index]})
    out.index = [i.split("[T.")[-1].rstrip("]") if "[T." in i else i for i in out.index]
    return out


BASE = "count ~ C(weekday) + C(month) + C(year)"


def daily_frame(dates: pd.Series, cal: pd.DataFrame) -> pd.DataFrame:
    d = cal.copy()
    d["count"] = dates.dt.normalize().value_counts().reindex(d.index, fill_value=0)
    d["month"], d["year"] = d.index.month, d.index.year
    d["closure_term"] = d["closure_name"].fillna("none").map(lambda x: SHORT.get(x, x))
    d["holiday_term"] = d["holiday_name"].fillna("none").map(lambda x: SHORT.get(x, x))
    d["informal_term"] = d["informal_name"].fillna("none")
    for c in ["closure", "after_closure", "before_closure"]:
        d[c + "_i"] = d[c].astype(int)
    d["informal_i"] = d["informal_name"].notna().astype(int)
    return d


def expected_counts(d: pd.DataFrame, flag_cols: list[str], window: int = 7) -> pd.Series:
    """Fit the base model on days at least `window` days from any flagged day; predict all days."""
    flagged = d.index[d[flag_cols].any(axis=1)]
    near = pd.Series(False, index=d.index)
    for f in flagged:
        near[(d.index >= f - pd.Timedelta(days=window)) & (d.index <= f + pd.Timedelta(days=window))] = True
    model, _ = fit_nb(BASE, d[~near])
    return model.predict(d)


def event_study(d: pd.DataFrame, events: pd.DatetimeIndex, expected: pd.Series, window=7, n_boot=2000):
    rng = np.random.default_rng(0)
    offsets = range(-window, window + 1)
    obs = np.full((len(events), len(offsets)), np.nan)
    exp = np.full_like(obs, np.nan)
    for i, e in enumerate(events):
        for j, k in enumerate(offsets):
            day = e + pd.Timedelta(days=k)
            if day in d.index:
                obs[i, j], exp[i, j] = d.at[day, "count"], expected[day]
    ratio = np.nansum(obs, 0) / np.nansum(exp, 0)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(events), len(events))
        boots.append(np.nansum(obs[idx], 0) / np.nansum(exp[idx], 0))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"offset_days": list(offsets), "obs_over_expected": ratio, "ci_low": lo, "ci_high": hi})


def displacement(d: pd.DataFrame, expected: pd.Series) -> pd.DataFrame:
    """Observed vs expected complaints in the Mon-Sun week of each weekday closure."""
    rows = []
    for day in d.index[d["closure"]]:
        wk_start = day - pd.Timedelta(days=day.dayofweek)
        wk = d.loc[wk_start: wk_start + pd.Timedelta(days=6)]
        if len(wk) < 7:
            continue
        rows.append({"holiday": SHORT.get(d.at[day, "closure_name"], d.at[day, "closure_name"]),
                     "date": day.date(), "week_observed": wk["count"].sum(),
                     "week_expected": expected[wk.index].sum(),
                     "holiday_day_shortfall": expected[day] - d.at[day, "count"]})
    out = pd.DataFrame(rows)
    out["week_ratio"] = out["week_observed"] / out["week_expected"]
    return out


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_rate_ratios(tables: dict[str, pd.DataFrame], title: str, path: Path):
    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (sub, t) in zip(axes, tables.items()):
        t = t.sort_values("rate_ratio")
        y = np.arange(len(t))
        colors = [RED if (p < 0.05 and r < 1) else GREEN if (p < 0.05 and r > 1) else GREY
                  for r, p in zip(t["rate_ratio"], t["p_value"])]
        ax.errorbar(t["rate_ratio"], y, xerr=[t["rate_ratio"] - t["ci_low"], t["ci_high"] - t["rate_ratio"]],
                    fmt="none", ecolor="#999", capsize=2)
        ax.scatter(t["rate_ratio"], y, c=colors, zorder=3)
        ax.set_yticks(y, t.index)
        ax.axvline(1, color="#333", lw=0.8)
        ax.set_xscale("log")
        ax.set(title=sub, xlabel="Rate ratio vs ordinary day (log scale, 95% CI)")
    fig.suptitle(title + "\nred = significantly fewer, green = significantly more (p < 0.05)", y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_event_study(es: dict[str, pd.DataFrame], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 5))
    for (label, e), c in zip(es.items(), [BLUE, RED, GREEN]):
        ax.plot(e["offset_days"], e["obs_over_expected"], marker="o", color=c, label=label)
        ax.fill_between(e["offset_days"], e["ci_low"], e["ci_high"], color=c, alpha=0.15)
    ax.axhline(1, color="#333", lw=0.8)
    ax.axvline(0, color="#333", lw=0.8, ls=":")
    ax.set_xticks(range(-7, 8))
    ax.set(title=title, xlabel="Days relative to holiday", ylabel="Observed / expected complaints")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


# --------------------------------------------------------------------------- #
def main(path: str, start: str, end: str):
    out = Path(__file__).parent / "output" / f"holidays_{start[:7]}_{end[:7]}"
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(path)
    cal = holiday_calendar(start, end)
    lines = [f"Holiday analysis, {start} to {end}", ""]
    tests = []

    def test(name, stat, p, detail=""):
        tests.append({"test": name, "statistic": stat, "p_value": p, "detail": detail})

    # ---------------- 1. Intake: received date ---------------- #
    rec = df["CCRB Received Date"]
    rec = rec[(rec >= start) & (rec < pd.Timestamp(end) + pd.Timedelta(days=1))]
    d = daily_frame(rec, cal)

    m0, _ = fit_nb(BASE, d)
    m1, alpha = fit_nb(BASE + " + closure_i + after_closure_i + before_closure_i + C(informal_term, Treatment('none'))", d)
    m_named, _ = fit_nb(BASE + " + C(closure_term, Treatment('none')) + after_closure_i + before_closure_i"
                        " + C(informal_term, Treatment('none'))", d)
    lr, df_, p = lr_test(m1, m0)
    test("Received: LR test, holiday terms vs base model", lr, p, f"df={df_}")
    for term in ["closure_i", "after_closure_i", "before_closure_i"]:
        red, _ = fit_nb(BASE + " + " + " + ".join(t for t in ["closure_i", "after_closure_i", "before_closure_i",
                                                                 "C(informal_term, Treatment('none'))"] if t != term), d)
        lr, df_, p = lr_test(m1, red)
        test(f"Received: LR test, {term.replace('_i', '')}", lr, p, f"df={df_}")
    general = pd.DataFrame({
        "rate_ratio": np.exp(m1.params[["closure_i", "after_closure_i", "before_closure_i"]]),
        "ci_low": np.exp(m1.conf_int().loc[["closure_i", "after_closure_i", "before_closure_i"], 0]),
        "ci_high": np.exp(m1.conf_int().loc[["closure_i", "after_closure_i", "before_closure_i"], 1]),
        "p_value": m1.pvalues[["closure_i", "after_closure_i", "before_closure_i"]]})
    general.index = ["Holiday (office closed)", "Next business day after", "Business day before"]
    named_closure = rate_ratio_table(m_named, "C(closure_term")
    named_informal = rate_ratio_table(m_named, "C(informal_term")
    lines += ["RECEIVED DATE (intake)", f"NB alpha={alpha:.3f}", "General holiday terms:",
              general.round(3).to_string(), "", "Each holiday (office-closure day):",
              named_closure.round(3).to_string(), "", "Informal holiday days (offices open):",
              named_informal.round(3).to_string(), ""]

    # Mann-Whitney: weekday closures vs ordinary days of the same weekday
    hol = d[d["closure"]]
    ordinary = d[d["business_day"] & ~d["after_closure"] & ~d["before_closure"] & d["informal_name"].isna()]
    same_wd = ordinary[ordinary["weekday"].isin(hol["weekday"].unique())]
    mw = stats.mannwhitneyu(hol["count"], same_wd["count"], alternative="two-sided")
    test("Received: Mann-Whitney U, closure days vs ordinary weekdays", mw.statistic, mw.pvalue,
         f"median holiday={hol['count'].median():.0f}, median ordinary weekday={same_wd['count'].median():.0f}, "
         f"n={len(hol)} vs {len(same_wd)}")
    wkend = d[(d["weekday"] >= 5) & ~d["closure"]]
    mw2 = stats.mannwhitneyu(hol["count"], wkend["count"], alternative="two-sided")
    test("Received: Mann-Whitney U, closure days vs weekends", mw2.statistic, mw2.pvalue,
         f"median holiday={hol['count'].median():.0f}, median weekend={wkend['count'].median():.0f}")

    expected = expected_counts(d, ["closure", "informal_i"])
    es_rec = event_study(d, d.index[d["closure"]], expected)
    disp = displacement(d, expected)
    wk = disp["week_ratio"]
    t1 = stats.ttest_1samp(np.log(wk), 0)
    test("Received: t-test, log(holiday-week observed / expected) = 0", t1.statistic, t1.pvalue,
         f"mean week ratio={wk.mean():.3f} (1 = fully made up), n weeks={len(wk)}")
    lines += [f"Holiday-week displacement: mean observed/expected for the whole week = {wk.mean():.3f} "
              f"(median {wk.median():.3f}); mean shortfall on the holiday itself = "
              f"{disp['holiday_day_shortfall'].mean():.1f} complaints", ""]

    # Hour profile (only timed records)
    timed = rec[has_clock_time(rec)]
    hr = pd.DataFrame({"day": timed.dt.normalize(), "hour": timed.dt.hour})
    hr = hr.join(d[["closure", "weekday"]], on="day")
    groups = {"Ordinary weekday": d.index[d["business_day"]], "Holiday (closed)": d.index[d["closure"]],
              "Weekend": d.index[(d["weekday"] >= 5) & ~d["closure"]]}
    prof = {}
    for k, idx in groups.items():
        sub = hr[hr["day"].isin(idx)]
        prof[k] = sub.groupby("hour").size().reindex(range(24), fill_value=0) / len(idx)
    prof = pd.DataFrame(prof)

    # ---------------- 2. Incidents: incident date ---------------- #
    inc = df["Incident Date"]
    inc = inc[(inc >= start) & (inc <= end)]
    di = daily_frame(inc, cal)
    i0, _ = fit_nb(BASE, di)
    i1, ialpha = fit_nb(BASE + " + C(holiday_term, Treatment('none')) + C(informal_term, Treatment('none'))", di)
    lr, df_, p = lr_test(i1, i0)
    test("Incident: LR test, holiday terms vs base model", lr, p, f"df={df_}")
    inc_named = rate_ratio_table(i1, "C(holiday_term")
    inc_informal = rate_ratio_table(i1, "C(informal_term")
    hol_i = di[di["holiday_name"].notna()]
    any_h, _ = fit_nb(BASE + " + hol_any", di.assign(hol_any=di["holiday_name"].notna().astype(int)))
    rr_any = np.exp(any_h.params["hol_any"])
    test("Incident: any holiday indicator (Wald)", any_h.tvalues["hol_any"], any_h.pvalues["hol_any"],
         f"rate ratio={rr_any:.3f}, n holiday days={len(hol_i)}")
    di["hol_any"] = di["holiday_name"].notna().astype(int)
    expected_i = expected_counts(di, ["hol_any", "informal_i"])
    es_inc = event_study(di, di.index[di["holiday_name"].notna()], expected_i)
    lines += ["INCIDENT DATE (when the encounter happened)", f"NB alpha={ialpha:.3f}",
              f"Any-holiday rate ratio: {rr_any:.3f}", "Each holiday (actual date):",
              inc_named.round(3).to_string(), "", "Informal holiday days:", inc_informal.round(3).to_string(), ""]

    # ---------------- Save ---------------- #
    tests = pd.DataFrame(tests)
    lines += ["STATISTICAL TESTS", tests.to_string(index=False, float_format=lambda x: f"{x:.4g}")]
    (out / "holiday_results.txt").write_text("\n".join(lines))
    tests.to_csv(out / "holiday_tests.csv", index=False)
    pd.concat({"general": general, "closure": named_closure, "informal": named_informal}).to_csv(
        out / "received_rate_ratios.csv")
    pd.concat({"holiday": inc_named, "informal": inc_informal}).to_csv(out / "incident_rate_ratios.csv")
    disp.to_csv(out / "received_holiday_week_displacement.csv", index=False)
    es_rec.to_csv(out / "received_event_study.csv", index=False)
    es_inc.to_csv(out / "incident_event_study.csv", index=False)
    print("\n".join(lines))

    # ---------------- Figures ---------------- #
    span = f"{start[:7]} to {end[:7]}"
    plot_rate_ratios({"Office-closure holidays": named_closure,
                      "Informal days + adjacent business days": pd.concat([named_informal, general.iloc[1:]])},
                     f"Complaints RECEIVED on holidays vs ordinary days ({span})", out / "hol01_received_rate_ratios.png")
    plot_event_study({"Received date (around office-closure holidays)": es_rec},
                     out / "hol02_received_event_study.png",
                     f"Complaints received around holidays, observed / expected ({span}; 95% bootstrap CI)")

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    for (k, s), c in zip(prof.items(), [BLUE, RED, GREEN]):
        axes[0].plot(s.index, s.values, marker="o", ms=3, color=c, label=k)
    axes[0].set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    axes[0].set(title="Complaints received per hour, by type of day", xlabel="Hour of day",
                ylabel="Mean complaints per hour")
    axes[0].legend(frameon=False)
    x = np.arange(len(disp))
    axes[1].hist(disp["week_ratio"], bins=20, color=BLUE)
    axes[1].axvline(1, color="#333", lw=1)
    axes[1].axvline(disp["week_ratio"].mean(), color=RED, lw=1.5, ls="--",
                    label=f"mean = {disp['week_ratio'].mean():.2f}")
    axes[1].set(title="Whole holiday week: observed / expected", xlabel="Week ratio (1 = volume fully made up)",
                ylabel="Holiday weeks")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "hol03_received_hours_and_displacement.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / 'hol03_received_hours_and_displacement.png'}")

    plot_rate_ratios({"Holidays (actual date)": inc_named, "Informal holiday days": inc_informal},
                     f"Incidents OCCURRING on holidays vs ordinary days ({span})", out / "hol04_incident_rate_ratios.png")
    plot_event_study({"Incident date (around holidays)": es_inc}, out / "hol05_incident_event_study.png",
                     f"Incidents around holidays, observed / expected ({span}; 95% bootstrap CI)")

    # Daily series with holidays marked, one sample year
    yr = d.loc["2024-01-01":"2024-12-31"] if "2024-06-01" in d.index else d.iloc[-366:]
    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.bar(yr.index, yr["count"], color=np.where(yr["weekday"] >= 5, "#BBBBBB", BLUE), width=1)
    for day in yr.index[yr["closure"]]:
        ax.axvline(day, color=RED, lw=1, alpha=0.7)
        ax.text(day, yr["count"].max() * 1.02, SHORT.get(yr.at[day, "closure_name"], yr.at[day, "closure_name"]),
                rotation=90, fontsize=7, color=RED, ha="center", va="bottom")
    ax.set(title=f"Complaints received per day in {yr.index[0].year}: holidays (red), weekends (grey)",
           ylabel="Complaints")
    fig.savefig(out / "hol06_daily_with_holidays.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / 'hol06_daily_with_holidays.png'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--start", default="2020-07-01")
    p.add_argument("--end", default="2025-06-30")
    a = p.parse_args()
    main(a.csv, a.start, a.end)
