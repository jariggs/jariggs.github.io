"""
Giving Tuesday Time Series Project -- Step 2
Data review: outliers, unusual patterns and possible systematic issues in
the weekly series for
    Q11 - Made a financial donation to a registered charity.

Input : Raw_survey_data_-_Week_219.xlsx
Output: step2_weekly_diagnostics.csv, fig_q11_pchart.png, printed checks
Packages: pandas, numpy, scipy, statsmodels, matplotlib
    pip install pandas openpyxl numpy scipy statsmodels matplotlib
"""

# ---------------------------------------------------------------------------
# 1. Imports and settings
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
import matplotlib
matplotlib.use("Agg")                 # draw to file, no screen needed
import matplotlib.pyplot as plt
import matplotlib.dates

DATA_FILE = "Raw_survey_data_-_Week_219.xlsx"
Q11 = "Q11 - Made a financial donation to a registered charity."
WEEK = "qtaWeek"
SIZE_CHANGE_WEEK = 187               # first week with ~200 respondents

def col(prefix):
    """Return the single column whose header starts with `prefix`
    (many headers are very long, so we match on the start)."""
    return next(c for c in df.columns if c.startswith(prefix))

# ---------------------------------------------------------------------------
# 2. Load and prepare respondent-level data
# ---------------------------------------------------------------------------
df = pd.read_excel(DATA_FILE)
df["y"] = df[Q11].str.endswith("Yes").astype(int)        # 1 = donated

# Interview start time -> datetime ("12 Jan 2026 - 10:25:28 EST")
df["start_dt"] = pd.to_datetime(
    df["Start Time"].str.replace(" - ", " ", regex=False)
                    .str.replace(r"\s+E[SD]T$", "", regex=True),
    format="%d %b %Y %H:%M:%S")
# Day of fieldwork within the survey week (0 = first day the week opened)
first_day = df.groupby(WEEK)["start_dt"].transform("min").dt.normalize()
df["field_day"] = (df["start_dt"].dt.normalize() - first_day).dt.days

# ---------------------------------------------------------------------------
# 3. Basic integrity checks
# ---------------------------------------------------------------------------
print("Duplicate respondent IDs (pmid):", df["pmid"].duplicated().sum())
print("Missing Q11 answers:", df[Q11].isna().sum())
print("Language values:", df["Language"].unique())
print("Respondents per week:\n", df[WEEK].value_counts().sort_index().describe())

# Interview length (LOI, minutes): missing values and extremes
print("LOI missing by week:\n",
      df["LOI"].isna().groupby(df[WEEK]).sum().loc[lambda s: s > 0])
print("LOI < 4 minutes:", (df["LOI"] < 4).sum(),
      "| LOI > 120 minutes:", (df["LOI"] > 120).sum())

# Survey weights: are they normalised to mean 1 within each week?
print("Weight mean by week (min, max):",
      df.groupby(WEEK)["WEIGHT"].mean().agg(["min", "max"]).round(4).tolist())

# ---------------------------------------------------------------------------
# 4. Demographic stability (quota variables) across weeks
#    Large week-to-week swings would point to sampling problems.
# ---------------------------------------------------------------------------
for q in ["qtaAge", "qtaRegion", "hGender - *** gender normalized ***"]:
    shares = pd.crosstab(df[WEEK], df[q], normalize="index")
    print(f"{q[:20]}: largest weekly share range across categories =",
          round((shares.max() - shares.min()).max(), 3))

# ---------------------------------------------------------------------------
# 5. Questionnaire changes: columns that start or stop being asked
#    (a column counts as "asked" in a week if >5% of rows are non-missing)
# ---------------------------------------------------------------------------
asked = df.notna().groupby(df[WEEK]).mean() > 0.05
changes = asked.loc[:, asked.nunique() > 1]
spans = pd.Series({c: f"{changes.index[changes[c]].min()}-"
                       f"{changes.index[changes[c]].max()}" for c in changes.columns})
for span, cols in spans.groupby(spans):
    print(f"  asked weeks {span}: {len(cols)} column(s), e.g. {cols.index[0][:50]}")

# ---------------------------------------------------------------------------
# 6. Weekly series + outlier test (p-chart)
#    Under pure random sampling, each week's share is binomial with
#    standard error sqrt(p(1-p)/n). z = (p_week - p_overall) / SE.
#    |z| > 2 is unusual; |z| > 3.06 is the Bonferroni cut-off for 45 weeks.
# ---------------------------------------------------------------------------
wk = df.groupby(WEEK).agg(start=("start_dt", "min"), n=("y", "size"),
                          yes=("y", "sum"))
wk["week_start"] = wk["start"].dt.to_period("W-SUN").dt.start_time
wk["p"] = wk["yes"] / wk["n"]
wk["p_weighted"] = df.groupby(WEEK).apply(
    lambda g: np.average(g["y"], weights=g["WEIGHT"]))
p_bar = wk["yes"].sum() / wk["n"].sum()
wk["se"] = np.sqrt(p_bar * (1 - p_bar) / wk["n"])
wk["z"] = (wk["p"] - p_bar) / wk["se"]
z_bonf = stats.norm.ppf(1 - 0.05 / (2 * len(wk)))
print(f"Overall % yes = {p_bar:.3%}; Bonferroni |z| cut-off = {z_bonf:.2f}")
print(wk.loc[wk["z"].abs() > 2, ["week_start", "n", "yes", "p", "z"]])

# Over-dispersion: is week-to-week variation larger than sampling noise?
# Sum of z^2 ~ chi-square with (weeks - 1) df if all weeks share one rate.
def dispersion(sub):
    pb = sub["yes"].sum() / sub["n"].sum()
    chi2 = (((sub["p"] - pb) ** 2) / (pb * (1 - pb) / sub["n"])).sum()
    return round(chi2, 1), len(sub) - 1, round(stats.chi2.sf(chi2, len(sub) - 1), 4)
print("Dispersion (chi2, df, p) all weeks :", dispersion(wk))
print("                        weeks <187 :", dispersion(wk.loc[:SIZE_CHANGE_WEEK - 1]))
print("                        weeks >=187:", dispersion(wk.loc[SIZE_CHANGE_WEEK:]))

# Level shift when the sample size doubled?
pre, post = wk.loc[:SIZE_CHANGE_WEEK - 1], wk.loc[SIZE_CHANGE_WEEK:]
print("Pre/post sample-size change z-test:",
      proportions_ztest([pre["yes"].sum(), post["yes"].sum()],
                        [pre["n"].sum(), post["n"].sum()]))

# Trend and autocorrelation
lr = stats.linregress(np.arange(len(wk)), wk["p"])
print(f"Linear trend: {lr.slope * 100:.3f} pts/week, p = {lr.pvalue:.2f}")
print("ACF lags 0-6:", acf(wk["p"], nlags=6).round(2))
print(acorr_ljungbox(wk["p"], lags=[1, 4, 8]))

# Weighted vs unweighted difference (percentage points)
print("Weighted - unweighted (pts):",
      ((wk["p_weighted"] - wk["p"]) * 100).describe().round(2).to_dict())

# ---------------------------------------------------------------------------
# 7. Do the outlier weeks also spike on other giving items?
#    A real-world event should move related behaviours together; a data
#    problem often shows up on one item only or on every item at once.
# ---------------------------------------------------------------------------
items = [c for c in df.columns if c.startswith("Q11 - ") and df[c].notna().all()]
item_rates = pd.DataFrame({c[6:50]: df[c].str.endswith("Yes")
                           for c in items}).groupby(df[WEEK]).mean()
item_z = (item_rates - item_rates.mean()) / item_rates.std()
print(item_z.loc[wk.index[wk["z"].abs() > 2]].T.round(1))

# ---------------------------------------------------------------------------
# 8. Internal consistency: Q11 "Yes" vs the follow-up amount question
#    Respondents who said Yes to Q11 are then asked how much they gave to a
#    registered charity (Q13BA); they can tick "I have not given money to this
#    type of recipient within just the past 7 days" -- a contradiction.
# ---------------------------------------------------------------------------
none_box = col("Q13BAxNone_1")
df["contradiction"] = (df["y"] == 1) & df[none_box].astype(str).str.startswith("I have not")
wk["contradictions"] = df.groupby(WEEK)["contradiction"].sum()
wk["contra_rate"] = wk["contradictions"] / wk["yes"]
print("Contradictions:", wk["contradictions"].sum(), "of", wk["yes"].sum(), "Yes answers")
print("Contradiction rate pre/post week 187:",
      proportions_ztest([wk.loc[:SIZE_CHANGE_WEEK - 1, "contradictions"].sum(),
                         wk.loc[SIZE_CHANGE_WEEK:, "contradictions"].sum()],
                        [pre["yes"].sum(), post["yes"].sum()]))
wk["p_consistent"] = (wk["yes"] - wk["contradictions"]) / wk["n"]

# Amount given to a registered charity vs total given (Q15B)
amt, total = df[col("Q13BA -")], df[col("Q15B")]
print("Charity amount > total amount given:", (amt > total).sum())
print("Charity amount distribution ($):",
      amt.describe(percentiles=[.5, .9, .99]).round(0).to_dict())

# ---------------------------------------------------------------------------
# 9. Fieldwork timing: share of interviews on day 5+ of fieldwork, and
#    whether % yes differs by fieldwork day
# ---------------------------------------------------------------------------
wk["late_share"] = df.groupby(WEEK)["field_day"].apply(lambda s: (s >= 4).mean())
print("Share of interviews on day 5+ (weeks 175-202 vs 203-219):",
      round(wk.loc[:202, "late_share"].mean(), 3),
      round(wk.loc[203:, "late_share"].mean(), 3))
print(df.groupby(df["field_day"].clip(upper=4))["y"].agg(["mean", "size"]))
print("Chi-square, fieldwork day vs Q11:",
      stats.chi2_contingency(pd.crosstab(df["field_day"].clip(upper=4), df["y"]))[:2])

# ---------------------------------------------------------------------------
# 10. Chart: weekly % yes with binomial control limits (p-chart)
# ---------------------------------------------------------------------------
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
x = wk["week_start"]
ax.fill_between(x, 100 * (p_bar - 3 * wk["se"]), 100 * (p_bar + 3 * wk["se"]),
                step="mid", color="#e8f1fc", label="±3 SE (sampling noise)")
ax.fill_between(x, 100 * (p_bar - 2 * wk["se"]), 100 * (p_bar + 2 * wk["se"]),
                step="mid", color="#cfe2f8", label="±2 SE")
ax.axhline(100 * p_bar, color=MUTED, lw=1, ls="--")
ax.plot(x, 100 * wk["p"], color=BLUE, lw=2, marker="o", ms=4, label="% Yes")
flag = wk["z"].abs() > 2
ax.scatter(x[flag], 100 * wk.loc[flag, "p"], s=60, color=ORANGE, zorder=5,
           edgecolor="white", linewidth=1.5, label="Outside ±2 SE")
for d, p in zip(x[flag], wk.loc[flag, "p"]):
    ax.annotate(d.strftime("%b %d"), (d, 100 * p), textcoords="offset points",
                xytext=(0, 8 if p > p_bar else -14), ha="center",
                fontsize=8, color=INK)
ax.axvline(wk.loc[SIZE_CHANGE_WEEK, "week_start"], color=MUTED, lw=1, ls=":")
ax.text(wk.loc[SIZE_CHANGE_WEEK, "week_start"], 7, " sample size 100 → 200",
        fontsize=8, color=MUTED, va="bottom")
ax.set_ylim(5, 40)
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
ax.set_ylabel("% Yes", color=INK)
ax.set_title("Q11 Made a financial donation to a registered charity: % Yes by week",
             fontsize=10, color=INK, loc="left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#eeeeee"); ax.tick_params(colors=MUTED, labelsize=8)
ax.legend(fontsize=8, frameon=False, ncol=4, loc="lower center",
          bbox_to_anchor=(0.5, -0.28))
fig.tight_layout(); fig.savefig("fig_q11_pchart.png")

# ---------------------------------------------------------------------------
# 11. Save the weekly diagnostics table
# ---------------------------------------------------------------------------
out = wk[["week_start", "n", "yes", "p", "p_weighted", "z", "contradictions",
          "p_consistent", "late_share"]].copy()
out["week_start"] = out["week_start"].dt.date
out.round(4).to_csv("step2_weekly_diagnostics.csv")
print("Saved step2_weekly_diagnostics.csv and fig_q11_pchart.png")
