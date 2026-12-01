"""
Step 12 - Count regression: Poisson vs negative binomial.

Goal: EXPLAIN daily incident counts with weekday, yearly-cycle, holiday
and event terms, and compare the Poisson and negative binomial models.

Input : data/daily_series_model.csv  (Step 8: 01/01/2000-08/31/2026)
        data/holiday_markers.csv     (Step 6: actual-date holidays)
        data/change_points.csv       (Step 7: level segments)
Output: data/count_model_design.csv          (predictor table, reused in Step 13)
        data/count_model_effects.csv         (rate ratios, both models)
        data/count_model_fit_comparison.csv
        fig17_count_model_fit.png            (fit comparison)
        fig18_count_model_effects.png        (what drives the counts)

Both models use a log link:
    log(expected count) = level + weekday + yearly cycle + holidays + events
so every effect is a RATE RATIO: exp(coefficient). A rate ratio of 0.80
means 20% fewer incidents; 1.50 means 50% more (Steps 10-11 showed the
effects act as percentages).

Poisson:            variance = mean
Negative binomial:  variance = mean + alpha x mean^2   (NB2)
alpha > 0 allows extra variation ("overdispersion"); alpha = 0 gives Poisson.

Terms
-----
Level       One indicator per level segment found in Step 7 (10 segments).
            Without a level term every other effect would be biased,
            because the level ranges from about 8 to 20 per day.
Weekday     Monday is the reference day. Weekday x post-July-2020
            interaction terms let the weekly pattern change after 2020
            (Step 10: it weakened).
Yearly      Fourier terms: sine/cosine pairs of the day of year, K = 3
            pairs (BIC was within 2 points of its minimum from K = 3 to 6;
            the simplest was chosen).
Holidays    17 actual-date indicators (Step 6), plus 4 "around the holiday"
            terms from Step 4: day before and after Thanksgiving, 5 July,
            and 26-30 December.
Events      One-off days flagged in Step 7: 29 May-4 Jun 2020 (protests),
            15 Feb 2003 (anti-war protest), 31 Aug 2004 (Republican National
            Convention).

Standard errors: daily counts carry over a little from day to day (Step 8),
which makes ordinary standard errors too small. HAC (Newey-West) standard
errors with a 7-day window correct for this. HAC breaks down for a term
that covers a single day (that day is fitted exactly, so its HAC standard
error collapses towards zero), so each interval uses the LARGER of the
HAC and the ordinary model-based standard error - a conservative choice.
"""

# ---------------------------------------------------------------------------
# 1. Imports and data
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BLUE, ORANGE, GREY, DARK = "#2a6fdb", "#c2410c", "#6b7280", "#123a7a"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
K_FOURIER = 3
POST = pd.Timestamp("2020-07-01")       # start of the post-2020 weekday regime
HAC = dict(cov_type="HAC", cov_kwds={"maxlags": 7})
HOLIDAY_NAMES = {   # display names for the Step 6 marker columns
    "hol_christmas_day": "Christmas Day", "hol_christmas_eve": "Christmas Eve",
    "hol_columbus_day": "Columbus Day", "hol_election_day": "Election Day",
    "hol_halloween": "Halloween", "hol_independence_day": "Independence Day",
    "hol_juneteenth": "Juneteenth", "hol_labor_day": "Labor Day",
    "hol_lincolns_birthday": "Lincoln's Birthday",
    "hol_martin_luther_king_jr_day": "Martin Luther King Jr. Day",
    "hol_memorial_day": "Memorial Day", "hol_new_years_day": "New Year's Day",
    "hol_new_years_eve": "New Year's Eve", "hol_st_patricks_day": "St. Patrick's Day",
    "hol_thanksgiving_day": "Thanksgiving Day", "hol_veterans_day": "Veterans Day",
    "hol_washingtons_birthday": "Washington's Birthday"}

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D")
idx = y.index
markers = pd.read_csv("data/holiday_markers.csv", parse_dates=["date"],
                      index_col="date").reindex(idx)
cps = pd.read_csv("data/change_points.csv", parse_dates=["start", "end"])

# ---------------------------------------------------------------------------
# 2. Build the predictors (design matrix)
# ---------------------------------------------------------------------------
X = pd.DataFrame(index=idx)

# Level: one indicator per segment; the first segment is the reference
seg = np.searchsorted(cps["start"].values, idx.values, side="right") - 1
seg_labels = [f"{s:%b %Y}-{e:%b %Y}" for s, e in zip(cps["start"], cps["end"])]
for k in range(1, len(cps)):
    X[f"level: {seg_labels[k]}"] = (seg == k).astype(float)

# Weekday (Monday = reference) and its change after July 2020
post = (idx >= POST).astype(float)
for d in range(1, 7):
    X[f"weekday: {DAYS[d]}"] = (idx.dayofweek == d).astype(float)
for d in range(1, 7):
    X[f"weekday post-2020: {DAYS[d]}"] = (idx.dayofweek == d) * post

# Yearly cycle: Fourier terms
angle = 2 * np.pi * (idx.dayofyear - 1) / 365.25
for k in range(1, K_FOURIER + 1):
    X[f"yearly sin{k}"] = np.sin(k * angle)
    X[f"yearly cos{k}"] = np.cos(k * angle)

# Holidays (actual dates) and around-the-holiday days
hol_cols = [c for c in markers.columns if c.startswith("hol_")]
for c in hol_cols:
    X[f"holiday: {HOLIDAY_NAMES[c]}"] = markers[c].astype(float)
thanksgiving = idx[markers["hol_thanksgiving_day"] == 1]   # actual dates
X["around: day before Thanksgiving"] = idx.isin(thanksgiving - pd.Timedelta(days=1)).astype(float)
X["around: day after Thanksgiving"] = idx.isin(thanksgiving + pd.Timedelta(days=1)).astype(float)
X["around: 5 July"] = ((idx.month == 7) & (idx.day == 5)).astype(float)
X["around: 26-30 December"] = ((idx.month == 12) & idx.day.isin(range(26, 31))).astype(float)

# One-off events
X["event: 2020 protests (29 May-4 Jun)"] = ((idx >= "2020-05-29") & (idx <= "2020-06-04")).astype(float)
X["event: anti-war protest 15 Feb 2003"] = (idx == "2003-02-15").astype(float)
X["event: RNC 31 Aug 2004"] = (idx == "2004-08-31").astype(float)

X = sm.add_constant(X)
X.to_csv("data/count_model_design.csv", float_format="%.6f")   # reused in Step 13
print(f"Days: {len(y):,}   predictors: {X.shape[1]}")

# ---------------------------------------------------------------------------
# 3. Fit both models
#    Poisson: maximum likelihood.
#    Negative binomial (NB2): maximum likelihood, alpha estimated with the
#    coefficients.
#    Each is fitted twice: model-based standard errors (for the likelihood
#    and dispersion comparison) and HAC standard errors (for intervals).
# ---------------------------------------------------------------------------
pois = sm.Poisson(y, X).fit(disp=0, maxiter=200)
pois_hac = sm.Poisson(y, X).fit(disp=0, maxiter=200, **HAC)
nb = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(disp=0, maxiter=500)
nb_hac = sm.NegativeBinomial(y, X, loglike_method="nb2").fit(
    disp=0, maxiter=500, start_params=nb.params, **HAC)
alpha = nb.params["alpha"]
mu_p, mu_nb = pois.predict(), nb.predict()

# ---------------------------------------------------------------------------
# 4. Fit comparison
#    - Log-likelihood, AIC, BIC (lower AIC/BIC = better)
#    - Likelihood-ratio test of alpha = 0 (Poisson) against alpha > 0.
#      alpha = 0 is on the boundary, so the p-value is half the usual one.
#    - Pearson dispersion: sum((y - mu)^2 / Var) / (n - parameters);
#      about 1.0 if the model's variance assumption is right.
#    - Rootogram: observed number of days with each count vs the number
#      each model expects.
#    - PIT histogram: flat if the predicted distributions are right.
# ---------------------------------------------------------------------------
n, p = len(y), X.shape[1]
var_p, var_nb = mu_p, mu_nb + alpha * mu_nb ** 2
disp_p = ((y - mu_p) ** 2 / var_p).sum() / (n - p)
disp_nb = ((y - mu_nb) ** 2 / var_nb).sum() / (n - p - 1)
lr = 2 * (nb.llf - pois.llf)
lr_p = 0.5 * stats.chi2.sf(lr, 1)

kmax = 45
ks = np.arange(kmax + 1)
obs_freq = np.bincount(np.clip(y, 0, kmax), minlength=kmax + 1)
exp_p = stats.poisson.pmf(ks[:, None], mu_p[None, :]).sum(axis=1)
r_nb = 1 / alpha
exp_nb = stats.nbinom.pmf(ks[:, None], r_nb, r_nb / (r_nb + mu_nb[None, :])).sum(axis=1)
# share of days in the tails (0-4 and 25+): where the models differ most
tails = (ks <= 4) | (ks >= 25)
tail = {"observed": obs_freq[tails].sum(), "poisson": exp_p[tails].sum(),
        "negbin": exp_nb[tails].sum()}

rng = np.random.default_rng(42)
def pit(cdf_lo, cdf_hi):          # randomised probability integral transform
    return cdf_lo + rng.uniform(size=len(cdf_lo)) * (cdf_hi - cdf_lo)
pit_p = pit(stats.poisson.cdf(y - 1, mu_p), stats.poisson.cdf(y, mu_p))
pnb = r_nb / (r_nb + mu_nb)
pit_nb = pit(stats.nbinom.cdf(y - 1, r_nb, pnb), stats.nbinom.cdf(y, r_nb, pnb))
# distance from a flat histogram (10 bins): 0 = perfectly flat
def flatness(u):
    h = np.histogram(u, bins=10, range=(0, 1))[0] / len(u)
    return np.abs(h - 0.1).sum()

# Variance vs mean: group days by fitted mean, compare the observed variance
grp = pd.qcut(mu_nb, 20)
mv = pd.DataFrame({"mu": mu_nb, "y": y.values}).groupby(grp, observed=True).agg(
    mean=("mu", "mean"), var=("y", "var"))
# (the observed variance in each group also contains the spread of mu
#  inside the group, which is small with 20 narrow groups)

comp = pd.DataFrame({
    "Poisson": [pois.llf, pois.aic, pois.bic, disp_p, np.nan,
                tail["poisson"], flatness(pit_p),
                np.mean(np.abs(y - mu_p))],
    "Negative binomial": [nb.llf, nb.aic, nb.bic, disp_nb, alpha,
                          tail["negbin"], flatness(pit_nb),
                          np.mean(np.abs(y - mu_nb))],
}, index=["Log-likelihood", "AIC", "BIC", "Pearson dispersion (1 = right)",
          "alpha", f"Expected days at 0-4 or 25+ (observed {tail['observed']})",
          "PIT distance from flat (0 = right)", "Mean absolute error"])
comp.loc["Likelihood-ratio test of alpha = 0"] = [np.nan, lr]
comp.to_csv("data/count_model_fit_comparison.csv", float_format="%.4f")
print("\nFit comparison:")
print(comp.to_string(float_format=lambda v: f"{v:,.3f}"))
print(f"LR test p-value: {lr_p:.2e}")

# ---------------------------------------------------------------------------
# 5. Effects as rate ratios with 95% HAC confidence intervals
#    For post-2020 weekdays the effect is the SUM of the weekday term and
#    its post-2020 term, so its interval uses both (a linear combination).
# ---------------------------------------------------------------------------
def rate_ratios(res, res_model, label):
    # covariance: HAC, but never smaller than model-based on the diagonal.
    # Off-diagonal terms are rescaled to keep the HAC correlations.
    b = res.params
    Vh, Vm = res.cov_params(), res_model.cov_params()
    sd = np.sqrt(np.maximum(np.diag(Vh), np.diag(Vm)))
    corr = Vh / np.sqrt(np.outer(np.diag(Vh), np.diag(Vh)))
    V = pd.DataFrame(corr.values * np.outer(sd, sd), index=Vh.index, columns=Vh.columns)
    rows = []
    names = [c for c in X.columns if c != "const" and not c.startswith("yearly")
             and not c.startswith("weekday post")]
    for c in names:
        se = np.sqrt(V.loc[c, c])
        rows.append((c, b[c], se))
    for d in DAYS[1:]:                       # combined post-2020 weekday effect
        a, c = f"weekday: {d}", f"weekday post-2020: {d}"
        est = b[a] + b[c]
        se = np.sqrt(V.loc[a, a] + V.loc[c, c] + 2 * V.loc[a, c])
        rows.append((f"weekday since Jul 2020: {d}", est, se))
    out = pd.DataFrame(rows, columns=["term", "coef", "se"]).set_index("term")
    out["rate_ratio"] = np.exp(out["coef"])
    out["ci_low"] = np.exp(out["coef"] - 1.96 * out["se"])
    out["ci_high"] = np.exp(out["coef"] + 1.96 * out["se"])
    out["p_value"] = 2 * stats.norm.sf(np.abs(out["coef"] / out["se"]))
    return out.add_prefix(f"{label}_")

eff = pd.concat([rate_ratios(pois_hac, pois, "poisson"),
                 rate_ratios(nb_hac, nb, "negbin")], axis=1)
eff.to_csv("data/count_model_effects.csv", float_format="%.4f")

# Does the weekly pattern really differ after 2020? Joint Wald test of the
# six post-2020 weekday terms (HAC covariance)
post_terms = [c for c in X.columns if c.startswith("weekday post")]
R = np.zeros((6, len(nb_hac.params)))
for i, c in enumerate(post_terms):
    R[i, list(nb_hac.params.index).index(c)] = 1
wald = nb_hac.wald_test(R, scalar=True)
print(f"\nPost-2020 weekday change, joint Wald test (NB, HAC): "
      f"chi2 = {float(wald.statistic):.1f}, p = {float(wald.pvalue):.2e}")

# Model-based vs HAC standard errors (how much autocorrelation widens them)
inflate = (nb_hac.bse / nb.bse).drop("alpha", errors="ignore")
print(f"HAC / model-based standard error (NB): median {inflate.median():.2f}")
# Poisson model-based standard errors vs NB model-based: shows how much a
# plain Poisson model understates uncertainty when the data are overdispersed
print(f"Poisson / NB model-based standard error: median "
      f"{(pois.bse / nb.bse.drop('alpha')).median():.2f}")

# Yearly cycle as a rate ratio over the year (Fourier part only)
fcols = [c for c in X.columns if c.startswith("yearly")]
days_of_year = pd.date_range("2001-01-01", "2001-12-31")
ang = 2 * np.pi * (days_of_year.dayofyear - 1) / 365.25
F = np.column_stack([fn(k * ang) for k in range(1, K_FOURIER + 1)
                     for fn in (np.sin, np.cos)])
yearly_rr = np.exp(F @ nb.params[fcols].values)
yr = pd.Series(yearly_rr, index=days_of_year)
print("\nYearly cycle (NB), rate ratio range: "
      f"{yr.min():.3f} ({yr.idxmin():%d %b}) to {yr.max():.3f} ({yr.idxmax():%d %b})")

show = eff[["negbin_rate_ratio", "negbin_ci_low", "negbin_ci_high",
            "poisson_rate_ratio", "poisson_ci_low", "poisson_ci_high"]]
print("\nRate ratios (95% HAC CI):")
print(show.round(3).to_string())

# ---------------------------------------------------------------------------
# 6. Figure 17 - fit comparison
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(14, 10))

a = ax[0, 0]                                   # hanging rootogram
a.bar(ks, np.sqrt(obs_freq), color="#d1d5db", width=0.9, label="Observed")
a.plot(ks, np.sqrt(exp_p), color=ORANGE, marker="o", markersize=3, linewidth=1.5,
       label="Poisson expected")
a.plot(ks, np.sqrt(exp_nb), color=DARK, marker="s", markersize=3, linewidth=1.5,
       label="Negative binomial expected")
a.set_xlabel("Incidents in a day (45 = 45 or more)")
a.set_ylabel("Square root of number of days")
a.set_title("(a) Rootogram: how often each daily count occurs", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

a = ax[0, 1]                                   # variance vs mean
a.scatter(mv["mean"], mv["var"], color=GREY, s=30, zorder=3,
          label="Observed variance (20 groups of days)")
mgrid = np.linspace(mv["mean"].min(), mv["mean"].max(), 100)
a.plot(mgrid, mgrid, color=ORANGE, linewidth=2, label="Poisson: variance = mean")
a.plot(mgrid, mgrid + alpha * mgrid ** 2, color=DARK, linewidth=2,
       label=f"Negative binomial: mean + {alpha:.3f} x mean squared")
a.set_xlabel("Fitted mean (incidents/day)")
a.set_ylabel("Variance of daily counts")
a.set_title("(b) Variance vs mean", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=9)

for a, u, col, name in [(ax[1, 0], pit_p, ORANGE, "Poisson"),
                        (ax[1, 1], pit_nb, DARK, "Negative binomial")]:
    a.hist(u, bins=20, range=(0, 1), color=col, alpha=0.85)
    a.axhline(len(u) / 20, color="#111827", linestyle="--", linewidth=1,
              label="Flat = distribution is right")
    a.set_xlabel("Probability integral transform (PIT)")
    a.set_ylabel("Number of days")
    a.set_title(f"({'c' if name == 'Poisson' else 'd'}) PIT histogram: {name}",
                loc="left", fontsize=11)
    a.legend(frameon=False, fontsize=9, loc="lower center")

for a in ax.flat:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    a.set_axisbelow(True)
fig.tight_layout()
fig.savefig("fig17_count_model_fit.png", dpi=150)

# ---------------------------------------------------------------------------
# 7. Figure 18 - what drives the counts (negative binomial, HAC 95% CIs)
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(14, 13))
gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], height_ratios=[1, 1, 1])

a = fig.add_subplot(gs[:, 0])                  # forest plot
groups = [("Weekday (vs Monday), 2000-Jun 2020", "weekday: "),
          ("Weekday (vs Monday), since Jul 2020", "weekday since Jul 2020: "),
          ("Holidays", "holiday: "), ("Around holidays", "around: "),
          ("Events", "event: ")]
labels, est, lo, hi, ypos, cols, heads = [], [], [], [], [], [], []
yv = 0
for title, prefix in groups:
    heads.append((yv, title)); yv += 1
    rows = eff[eff.index.str.startswith(prefix)]
    if prefix == "holiday: ":
        rows = rows.sort_values("negbin_rate_ratio")
    for term, r in rows.iterrows():
        labels.append(term.replace(prefix, ""))
        est.append(r["negbin_rate_ratio"]); lo.append(r["negbin_ci_low"])
        hi.append(r["negbin_ci_high"]); ypos.append(yv)
        cols.append(BLUE if r["negbin_ci_low"] > 1 or r["negbin_ci_high"] < 1 else "#9ca3af")
        yv += 1
    yv += 0.5
est, lo, hi, ypos = map(np.array, (est, lo, hi, ypos))
a.hlines(ypos, np.clip(lo, 0.25, 8), np.clip(hi, 0.25, 8), color=cols, linewidth=2)
a.scatter(np.clip(est, 0.25, 8), ypos, color=cols, s=28, zorder=3)
a.axvline(1, color="#111827", linewidth=1)
a.set_xscale("log")
a.set_xlim(0.25, 8)
a.set_xticks([0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8], ["0.25", "0.5", "0.75", "1", "1.5", "2", "4", "8"])
a.xaxis.set_minor_formatter(plt.NullFormatter())   # no clutter on log axis
a.set_yticks(ypos, labels, fontsize=8.5)
for yh, t in heads:
    a.text(0.26, yh, t, fontsize=9.5, fontweight="bold", va="center")
a.invert_yaxis()
a.set_xlabel("Rate ratio (log scale; 1 = no effect)")
a.set_title("(a) Effects as rate ratios, negative binomial, 95% CI\n"
            "blue = clearly different from 1; weekdays relative to Monday",
            loc="left", fontsize=11)
a.grid(axis="x", color="#e5e7eb", linewidth=0.8)

a = fig.add_subplot(gs[0, 1])                  # yearly cycle
a.plot(yr.index, yr.values, color=BLUE, linewidth=2)
a.axhline(1, color="#111827", linewidth=0.8)
a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
a.set_ylabel("Rate ratio")
a.set_title("(b) Yearly cycle (Fourier terms)", loc="left", fontsize=11)

a = fig.add_subplot(gs[1, 1])                  # level segments
base = np.exp(nb.params["const"])
lev = [base] + [base * np.exp(nb.params[f"level: {l}"]) for l in seg_labels[1:]]
for s, e, v in zip(cps["start"], cps["end"], lev):
    a.hlines(v, s, e, color=ORANGE, linewidth=3)
a.set_ylabel("Incidents/day (Monday, reference)")
a.set_ylim(0, None)
a.xaxis.set_major_locator(mdates.YearLocator(4))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.set_title("(c) Level by segment (Monday-equivalent, no holiday)", loc="left", fontsize=11)

a = fig.add_subplot(gs[2, 1])                  # observed vs fitted, monthly
obs_m = y.resample("MS").mean()
a.plot(obs_m.index, obs_m.values, color=GREY, linewidth=1, label="Observed")
a.plot(obs_m.index, pd.Series(mu_nb, index=idx).resample("MS").mean(), color=DARK,
       linewidth=1.5, label="Negative binomial fitted")
a.plot(obs_m.index, pd.Series(mu_p, index=idx).resample("MS").mean(), color=ORANGE,
       linewidth=1, linestyle="--", label="Poisson fitted")
a.set_ylabel("Mean incidents/day")
a.set_ylim(0, None)
a.xaxis.set_major_locator(mdates.YearLocator(4))
a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
a.set_title("(d) Monthly mean: observed vs fitted", loc="left", fontsize=11)
a.legend(frameon=False, fontsize=8.5, loc="upper right")

for a in fig.axes:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("fig18_count_model_effects.png", dpi=150)
print("\nSaved fig17_count_model_fit.png and fig18_count_model_effects.png")
plt.show()
