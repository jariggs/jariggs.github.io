"""
Giving Tuesday Time Series Project -- Step 7
Do holidays affect the share of people donating to a registered charity?

Holiday measure: exposure to a holiday in the respondent's own past-7-days
window, using the expanded federal + religious calendar from Step 6.
Data: the 7,615 respondents kept in Step 3 (contradictory Yes answers
removed), unweighted.

Tests
  A. Weekly binomial / quasi-binomial GLM: weekly Yes out of n ~ share exposed
     (quasi-binomial allows for the extra week-to-week variation found in
     Step 2 and gives the honest standard errors).
  B. Weekly time series regression: SARIMAX with AR(1) errors.
  C. Respondent-level logistic regression with survey-week fixed effects and
     day-of-week controls: compares exposed and unexposed people interviewed
     in the SAME week, so week-level shocks cannot drive the result.
  D. Holiday-by-holiday: respondents exposed to each holiday vs respondents
     exposed to no holiday (Bonferroni-adjusted).
  E. Comparison with the narrower Step 5 set (federal + Good Friday/Easter).

Input : respondent_exposure.csv, q11_model_data_v2.csv, holidays_expanded_2026.csv
Output: step7_holiday_effects.csv, step7_model_summary.csv, printed results
Packages: pandas, numpy, statsmodels
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest
from statsmodels.stats.power import NormalIndPower
from statsmodels.tsa.statespace.sarimax import SARIMAX

r = pd.read_csv("respondent_exposure.csv", parse_dates=["iv_date"])
r["events"] = r["events"].fillna("")
r["dow"] = r["iv_date"].dt.day_name()
wk = pd.read_csv("q11_model_data_v2.csv")
hol = pd.read_csv("holidays_expanded_2026.csv", parse_dates=["start", "end"])
summary = []                                   # collects headline results

def or_ci(b, se):
    """Odds ratio with 95% confidence interval from a log-odds coefficient."""
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se)

# ---------------------------------------------------------------------------
# 2. Descriptive comparison
# ---------------------------------------------------------------------------
print("Yes rate by exposure:\n",
      r.groupby("exp_any")["y"].agg(["mean", "size"]).round(4))

# ---------------------------------------------------------------------------
# 3. Test A: weekly GLMs on actual counts
#    Coefficient = change in log-odds of Yes from 0% to 100% of a week exposed.
# ---------------------------------------------------------------------------
endog = np.column_stack([wk["yes_actual"], wk["total_actual"] - wk["yes_actual"]])

def weekly_glm(cols, label):
    X = sm.add_constant(wk[cols])
    m = sm.GLM(endog, X, family=sm.families.Binomial()).fit()
    disp = m.pearson_chi2 / m.df_resid          # over-dispersion factor
    q = sm.GLM(endog, X, family=sm.families.Binomial()).fit(scale=disp)
    for c in cols:
        o, lo, hi = or_ci(q.params[c], q.bse[c])
        print(f"A. {label:28s} {c:26s} OR = {o:.3f} [{lo:.3f}, {hi:.3f}] "
              f"p = {q.pvalues[c]:.3f} (dispersion {disp:.2f})")
        summary.append({"test": f"A. Weekly quasi-binomial ({label})", "term": c,
                        "odds_ratio": o, "ci_low": lo, "ci_high": hi, "p": q.pvalues[c]})

weekly_glm(["share_exposed"], "any holiday")
weekly_glm(["share_exposed_federal", "share_exposed_religious"], "federal vs religious")

# ---------------------------------------------------------------------------
# 4. Test B: SARIMAX(1,0,0) on weekly % Yes with share exposed as regressor
#    Coefficient is in percentage points for a fully exposed week.
# ---------------------------------------------------------------------------
ts = wk.set_index(pd.to_datetime(wk["week_start"])).asfreq("W-MON")
arx = SARIMAX(ts["pct_yes"], exog=ts[["share_exposed_federal", "share_exposed_religious"]],
              order=(1, 0, 0), trend="c").fit(disp=False)
print("B. SARIMAX(1,0,0):\n",
      pd.DataFrame({"coef": arx.params, "se": arx.bse, "p": arx.pvalues}).round(3))
for c in ["share_exposed_federal", "share_exposed_religious"]:
    summary.append({"test": "B. SARIMAX AR(1) (pct points)", "term": c,
                    "effect_pts": arx.params[c], "ci_low": arx.params[c] - 1.96 * arx.bse[c],
                    "ci_high": arx.params[c] + 1.96 * arx.bse[c], "p": arx.pvalues[c]})

# ---------------------------------------------------------------------------
# 5. Test C: respondent-level logit with week fixed effects + day of week,
#    standard errors clustered by interview date
# ---------------------------------------------------------------------------
clusters = pd.factorize(r["iv_date"])[0]
def fe_logit(formula, terms, label):
    m = smf.logit(formula, data=r).fit(disp=False, cov_type="cluster",
                                       cov_kwds={"groups": clusters})
    for t in terms:
        o, lo, hi = or_ci(m.params[t], m.bse[t])
        print(f"C. {label:28s} {t:14s} OR = {o:.3f} [{lo:.3f}, {hi:.3f}] p = {m.pvalues[t]:.3f}")
        summary.append({"test": f"C. Week-FE logit ({label})", "term": t,
                        "odds_ratio": o, "ci_low": lo, "ci_high": hi, "p": m.pvalues[t]})

fe_logit("y ~ exp_any + C(dow) + C(qtaWeek)", ["exp_any"], "any holiday")
fe_logit("y ~ exp_federal + exp_religious + C(dow) + C(qtaWeek)",
         ["exp_federal", "exp_religious"], "federal vs religious")

# ---------------------------------------------------------------------------
# 6. Test D: each holiday vs respondents exposed to no holiday at all
#    (Bonferroni threshold = 0.05 / number of holidays tested)
# ---------------------------------------------------------------------------
base = r.loc[r["exp_any"] == 0, "y"]
events = list(dict.fromkeys(hol["event"]))
rows = []
for ev in events:
    g = r.loc[r["events"].str.split("; ").apply(lambda xs: ev in xs), "y"]
    if len(g) == 0:
        continue
    z, p = proportions_ztest([g.sum(), base.sum()], [len(g), len(base)])
    rows.append({"holiday": ev, "group": hol.loc[hol["event"] == ev, "group"].iloc[0],
                 "start": hol.loc[hol["event"] == ev, "start"].min().date(),
                 "n_exposed": len(g), "pct_yes_exposed": round(100 * g.mean(), 2),
                 "pct_yes_unexposed": round(100 * base.mean(), 2),
                 "difference_pts": round(100 * (g.mean() - base.mean()), 2),
                 "z": round(z, 2), "p": round(p, 3)})
tab = pd.DataFrame(rows)
bonf = 0.05 / len(tab)
tab["significant_bonferroni"] = tab["p"] < bonf
pd.set_option("display.width", 220)
print(f"D. Holiday-by-holiday (Bonferroni p < {bonf:.4f}):\n", tab.to_string(index=False))
tab.to_csv("step7_holiday_effects.csv", index=False)

# ---------------------------------------------------------------------------
# 7. Test E: the narrower Step 5 holiday set, for comparison
# ---------------------------------------------------------------------------
narrow = set(hol.loc[hol["group"] == "Federal", "event"]) | {"Good Friday", "Easter Sunday"}
r["exp_narrow"] = r["events"].str.split("; ").apply(
    lambda xs: int(any(x in narrow for x in xs)))
fe_logit("y ~ exp_narrow + C(dow) + C(qtaWeek)", ["exp_narrow"], "Step 5 set (narrow)")

# ---------------------------------------------------------------------------
# 8. Power: smallest difference detectable at 80% power, 5% two-sided,
#    for all exposed vs unexposed respondents (ignores clustering)
# ---------------------------------------------------------------------------
n1, n0, p0 = r["exp_any"].sum(), (r["exp_any"] == 0).sum(), base.mean()
h = NormalIndPower().solve_power(nobs1=n1, alpha=0.05, power=0.8, ratio=n0 / n1)
p1 = np.sin(np.arcsin(np.sqrt(p0)) + h / 2) ** 2
print(f"Minimum detectable difference (all exposed vs unexposed): "
      f"~{100 * (p1 - p0):.1f} points (base {100 * p0:.1f}%, exposed n = {n1:,})")
# ... and for a typical single holiday (~190 exposed respondents)
h1 = NormalIndPower().solve_power(nobs1=190, alpha=0.05, power=0.8, ratio=n0 / 190)
print(f"Minimum detectable difference for one holiday (n = 190): "
      f"~{100 * (np.sin(np.arcsin(np.sqrt(p0)) + h1 / 2) ** 2 - p0):.1f} points")

pd.DataFrame(summary).round(4).to_csv("step7_model_summary.csv", index=False)
print("Saved step7_holiday_effects.csv and step7_model_summary.csv")
