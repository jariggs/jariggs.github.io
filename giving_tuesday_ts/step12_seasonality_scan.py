"""
Giving Tuesday Time Series Project -- Step 12
Seasonality scan of every usable question in the survey.

With 45 weeks (Jan 12 - Nov 21, 2026) an annual seasonal cycle cannot be
estimated (it needs 2+ years). What CAN be tested is whether each question's
weekly results vary with the time of year (calendar month, season) or follow
a regular short cycle, more than sampling noise allows:

  T1 Month   : Kruskal-Wallis test of weekly values across calendar months.
  T2 Season  : Kruskal-Wallis across meteorological seasons
               (Winter Jan-Feb, Spring Mar-May, Summer Jun-Aug, Autumn Sep-Nov).
  T3 Month, adjusted : T1 after removing (a) level shifts at the two
               questionnaire changes (Apr 6 = week 187, Jul 6 = week 200),
               which line up with month boundaries, and (b) a linear trend.
               This guards against design changes or drift posing as seasonality.
  T4 4-week cycle, T5 13-week cycle : the series is adjusted as in T3, and
               the adjusted values are compared across cycle positions (week
               number modulo 4 or 13; Kruskal-Wallis).

Items
  * One row per survey column ("item"). Admin fields, IDs, free text, zip /
    state / county, the answer-order flag, interview length and weights are
    excluded.
  * Categorical items: the weekly share choosing each answer is a separate
    series (answers chosen by < 3% overall are skipped). For checkbox items
    (0 / label) and Yes/No items this is one series.
  * Numeric items: weekly mean (rating scales) or weekly median (money
    amounts and counts, which are very skewed).
  * Shares/means are among respondents asked the question; a week is used
    only if >= 20 respondents answered; an item needs >= 20 such weeks.
Multiple testing
  * Within an item: Bonferroni over its answer categories (p x k).
  * Across items: Benjamini-Hochberg false discovery rate per test.
  A test is "significant" when q < 0.05.

Input : Raw_survey_data_-_Week_219.xlsx
Output: step12_seasonality_scan.csv (one row per item),
        step12_seasonality_series.csv (one row per item-category series),
        fig_step12_pvalue_histograms.png, fig_step12_flagged_items.png
Packages: pandas, numpy, scipy, statsmodels, matplotlib
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import re
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.simplefilter("ignore")
DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
WEEK = "qtaWeek"
MIN_N_WEEK = 20          # respondents needed for a week to count
MIN_WEEKS = 20           # usable weeks needed for an item to be tested
MIN_SHARE = 0.03         # skip answer categories chosen by < 3% overall
BREAKS = [187, 200]      # questionnaire-change weeks (Step 2)
SEASON = {1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn",
          11: "Autumn", 12: "Winter"}

# Columns that are not survey questions or cannot be summarised as a series
EXCLUDE_PATTERNS = [r"^Start Time", r"^End Time", r"^pmid", r"^id$", r"^Language",
                    r"^qtaWeek", r"^state ", r"^county ", r"^zipCode", r"^hQ51Order",
                    r"^LOI", r"^WEIGHT", r"_other", r"^Q6B ", r"^Q13Aiv ", r"^Q37 "]
# Respondent profile variables (age, gender, region etc.): seasonality here
# would mean the SAMPLE changes through the year, not behaviour.
PROFILE_PATTERNS = [r"^age", r"^gender", r"^hGender", r"^qtaRegion", r"^qtaAge",
                    r"^ethnie", r"^occuOct", r"^rev2026", r"^scol", r"^Q57Oct",
                    r"^Q1D "]

# ---------------------------------------------------------------------------
# 2. Load data; week start dates (Monday of first fieldwork day, as Step 1)
# ---------------------------------------------------------------------------
df = pd.read_excel(DATA_FILE)
start = pd.to_datetime(df["Start Time"].str.replace(" - ", " ", regex=False)
                       .str.replace(r"\s+E[SD]T$", "", regex=True),
                       format="%d %b %Y %H:%M:%S")
week_start = start.groupby(df[WEEK]).min().dt.to_period("W-SUN").dt.start_time
weeks = pd.DataFrame({"week_start": week_start})
weeks["month"] = weeks["week_start"].dt.month
weeks["season"] = weeks["month"].map(SEASON)
weeks["regime"] = np.searchsorted(BREAKS, weeks.index, side="right")   # 0,1,2
weeks["t"] = np.arange(len(weeks))
print(f"{len(df):,} respondents, {len(weeks)} weeks, {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# 3. Build the list of items and their weekly series
# ---------------------------------------------------------------------------
def matches(col, patterns):
    return any(re.search(p, col) for p in patterns)

def item_kind(s):
    """'numeric' for true numeric answers, else 'categorical'."""
    v = s.dropna()
    if pd.api.types.is_numeric_dtype(v) and v.nunique() > 3:
        return "numeric"
    return "categorical"

def is_negative(label):
    """Labels treated as the 'not chosen' side of a two-answer item."""
    l = str(label).strip().lower()
    return l in {"0", "0.0"} or l.startswith(("non no", "no", "not "))

series_rows, items = [], []
for col in df.columns:
    s = df[col]
    if matches(col, EXCLUDE_PATTERNS) or s.notna().sum() == 0:
        continue
    asked = s.notna().groupby(df[WEEK]).sum()
    good_weeks = asked.index[asked >= MIN_N_WEEK]
    if len(good_weeks) < MIN_WEEKS or s.nunique() < 2:
        continue
    group = "Respondent profile" if matches(col, PROFILE_PATTERNS) else "Survey question"
    kind = item_kind(s)
    sub = pd.DataFrame({"w": df[WEEK], "v": s}).dropna()
    sub = sub[sub["w"].isin(good_weeks)]
    if kind == "numeric":
        skew = stats.skew(sub["v"])
        stat_name = "median" if abs(skew) > 2 else "mean"
        wk = sub.groupby("w")["v"].agg(stat_name)
        cats = [(f"weekly {stat_name}", wk)]
    else:
        lab = sub["v"].astype(str)
        shares = pd.crosstab(sub["w"], lab, normalize="index")
        overall = lab.value_counts(normalize=True)
        keep = [c for c in shares.columns if overall[c] >= MIN_SHARE]
        if shares.shape[1] == 2:        # two answers: one series is enough
            keep = [c for c in shares.columns if not is_negative(c)][:1] or keep[:1]
        cats = [(f"share: {c}", shares[c]) for c in keep]
    items.append({"column": col, "group": group, "kind": kind,
                  "n_weeks": len(good_weeks), "n_series": len(cats)})
    for label, wk in cats:
        series_rows.append({"column": col, "series": label,
                            "values": wk.reindex(weeks.index)})
print(f"Items tested: {len(items)} | weekly series: {len(series_rows)}")

# ---------------------------------------------------------------------------
# 4. Tests for one weekly series
# ---------------------------------------------------------------------------
def kw(values, groups):
    """Kruskal-Wallis across groups; ignores missing weeks and groups with
    fewer than 2 weeks. Returns p (NaN if fewer than 2 groups)."""
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    samples = [g["v"].values for _, g in d.groupby("g") if len(g) >= 2]
    if len(samples) < 2 or np.ptp(d["v"]) == 0:
        return np.nan
    return stats.kruskal(*samples).pvalue

def adjusted(values):
    """Remove questionnaire-regime level shifts and a linear trend (OLS)."""
    d = weeks.assign(v=values).dropna(subset=["v"])
    X = pd.get_dummies(d["regime"], prefix="r", dtype=float)
    X = X.loc[:, X.sum() > 0]
    X["t"] = d["t"]
    beta, *_ = np.linalg.lstsq(X.values, d["v"].values, rcond=None)
    out = pd.Series(np.nan, index=weeks.index)
    out[d.index] = d["v"].values - X.values @ beta
    return out

def longest_run(values):
    """Longest run of consecutive non-missing weeks (needed for cycles)."""
    ok = values.notna().values
    best, cur, best_end = 0, 0, -1
    for i, o in enumerate(ok):
        cur = cur + 1 if o else 0
        if cur > best:
            best, best_end = cur, i
    return values.iloc[best_end - best + 1: best_end + 1]

def cycle_p(values, period):
    """Remove questionnaire-regime level shifts and a linear trend (as in T3),
    then compare the detrended values across the positions of the cycle
    (week index modulo `period`). Uses the longest run of consecutive weeks.
    Calibration check on simulated white noise (n = 45, 3,000 runs): false-
    positive rate 6% for period 4 and 3% for period 13 at the 5% level. (A
    moving-average detrend was tried first but gave 11% for period 4.)"""
    run = longest_run(values)
    if len(run) < 2 * period + 2:
        return np.nan
    return kw(adjusted(run.reindex(weeks.index)).dropna(),
              (weeks.loc[run.index, "t"] % period).values)

for r in series_rows:
    v = r["values"]
    r["p_month"] = kw(v, weeks["month"])
    r["p_season"] = kw(v, weeks["season"])
    r["p_month_adj"] = kw(adjusted(v), weeks["month"])
    r["p_cycle4"] = cycle_p(v, 4)
    r["p_cycle13"] = cycle_p(v, 13)
    # Context (not a seasonality test): do levels differ between the three
    # questionnaire versions (weeks 175-186, 187-199, 200-219)?
    r["p_regime"] = kw(v, weeks["regime"])
    # Size of the month-to-month swing: range of monthly means
    mm = v.groupby(weeks["month"]).mean()
    r["monthly_range"] = mm.max() - mm.min()
    r["peak_month"] = pd.Timestamp(2026, int(mm.idxmax()), 1).strftime("%b")
    r["low_month"] = pd.Timestamp(2026, int(mm.idxmin()), 1).strftime("%b")

TESTS = ["p_month", "p_season", "p_month_adj", "p_cycle4", "p_cycle13", "p_regime"]
ser = pd.DataFrame([{k: v for k, v in r.items() if k != "values"} for r in series_rows])

# ---------------------------------------------------------------------------
# 5. Item-level p-values (Bonferroni within item) and FDR across items
# ---------------------------------------------------------------------------
it = pd.DataFrame(items).set_index("column")
for t in TESTS:
    g = ser.groupby("column")[t]
    k = g.count()
    it[t] = (g.min() * k).clip(upper=1.0)           # Bonferroni within item
    ok = it[t].notna()
    it.loc[ok, t.replace("p_", "q_")] = multipletests(it.loc[ok, t], method="fdr_bh")[1]
# Series that drives the month result for each item, and its swing
best = ser.loc[ser.groupby("column")["p_month"].idxmin().dropna()].set_index("column")
it["strongest_series"] = best["series"]
it["monthly_range"] = best["monthly_range"]
it["peak_month"], it["low_month"] = best["peak_month"], best["low_month"]

Q = [t.replace("p_", "q_") for t in TESTS]
it["sig_regime"] = it["q_regime"] < 0.05
print(f"Items whose level differs between questionnaire versions (q < 0.05): "
      f"{int(it['sig_regime'].sum())} of {int(it['q_regime'].notna().sum())}")
it["sig_month_or_season"] = (it[["q_month", "q_season"]] < 0.05).any(axis=1)
it["sig_month_adjusted"] = it["q_month_adj"] < 0.05
it["sig_cycle"] = (it[["q_cycle4", "q_cycle13"]] < 0.05).any(axis=1)
it["verdict"] = np.select(
    [it["sig_month_adjusted"], it["sig_month_or_season"], it["sig_cycle"]],
    ["Time-of-year variation (survives adjustment)",
     "Time-of-year variation (explained by design change / trend)",
     "Short cycle only"], default="No seasonal signal")
it["question"] = it.index.str.slice(0, 110)

pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 300)
print(it["verdict"].value_counts())
print(it.groupby(["group", "verdict"]).size())
cols = ["group", "strongest_series", "monthly_range", "peak_month", "low_month",
        "q_month", "q_season", "q_month_adj", "q_cycle4", "q_cycle13", "verdict"]
flag = it[it["verdict"] != "No seasonal signal"].sort_values("q_season")
print(flag[cols].rename(index=lambda c: c[:45]).round(4).to_string())

# How many items reach raw p < 0.05 on each test, versus the ~5% expected by
# chance if no item had any seasonality?
P = it[TESTS]
print(pd.DataFrame({"tested": P.notna().sum(), "raw_p_lt_0.05": (P < 0.05).sum(),
                    "expected_by_chance": (0.05 * P.notna().sum()).round(1),
                    "q_lt_0.05": (it[Q] < 0.05).sum().values}))
# Binomial test: is the number of raw p < 0.05 more than chance?
for t in TESTS:
    k, n = int((P[t] < 0.05).sum()), int(P[t].notna().sum())
    print(f"  {t:12s} {k}/{n} raw p<0.05, binomial p = "
          f"{stats.binomtest(k, n, 0.05, alternative='greater').pvalue:.4f}")

# ---------------------------------------------------------------------------
# 6. Save tables
# ---------------------------------------------------------------------------
it.reset_index()[["column", "question", "group", "kind", "n_weeks", "n_series",
                  "strongest_series", "monthly_range", "peak_month", "low_month"]
                 + TESTS + Q + ["verdict"]].round(5).to_csv(
    "step12_seasonality_scan.csv", index=False)
ser.round(5).to_csv("step12_seasonality_series.csv", index=False)

# ---------------------------------------------------------------------------
# 7. Figures
#   (a) distribution of item-level p-values for each test: if there were no
#       seasonality anywhere, p-values would be spread evenly (flat histogram);
#       a pile-up near 0 means more items vary than chance would explain.
#   (b) weekly series of the flagged items, with monthly means and the
#       questionnaire-change dates
# ---------------------------------------------------------------------------
names = {"p_regime": "Context: version shift", "p_month": "T1 Month", "p_season": "T2 Season", "p_month_adj": "T3 Month, adjusted",
         "p_cycle4": "T4 4-week cycle", "p_cycle13": "T5 13-week cycle"}
fig, axes = plt.subplots(1, 6, figsize=(12, 2.4), dpi=200, sharey=True)
for ax, t in zip(axes, TESTS):
    v = it[t].dropna()
    ax.hist(v, bins=np.linspace(0, 1, 11), color="#257de0", edgecolor="white")
    ax.axhline(len(v) / 10, color="#666666", ls="--", lw=1)     # flat = no signal
    ax.set_title(names[t], fontsize=8, loc="left", color="#191919")
    ax.set_xlabel("item p-value", fontsize=7)
    ax.tick_params(labelsize=6, colors="#666666")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("number of items", fontsize=7)
fig.tight_layout()
fig.savefig("fig_step12_pvalue_histograms.png")

top = flag.head(9)
if len(top):
    n = len(top); ncol = 3; nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.6 * nrow), dpi=200,
                             squeeze=False)
    for ax, (col, row) in zip(axes.flat, top.iterrows()):
        sr = next(r for r in series_rows
                  if r["column"] == col and r["series"] == row["strongest_series"])
        v = sr["values"]
        scale = 100 if row["kind"] == "categorical" else 1
        ax.scatter(weeks["week_start"], v * scale, s=8, color="#9c9c9c", zorder=2)
        mm = (v * scale).groupby(weeks["month"]).transform("mean")
        ax.step(weeks["week_start"], mm, where="mid", color="#257de0", lw=1.8, zorder=3)
        for b in BREAKS:
            ax.axvline(weeks.loc[b, "week_start"], color="#f47230", lw=0.8, ls=":")
        lab = row["strongest_series"].replace("share: ", "").replace("Oui Yes", "Yes")
        parts = col.split(" - ")
        title = (parts[0] + ": " + parts[1].strip()[:45] + "…") if len(parts) > 1 else col
        ax.set_title(title + "\n" + lab[:60], fontsize=6.5, loc="left", color="#191919")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(labelsize=6, colors="#666666")
        ax.set_ylabel("% of respondents" if scale == 100 else "value", fontsize=6)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("fig_step12_flagged_items.png")
print("Saved step12_seasonality_scan.csv, step12_seasonality_series.csv, "
      "fig_step12_pvalue_histograms.png, fig_step12_flagged_items.png")
