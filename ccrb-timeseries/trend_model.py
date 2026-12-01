"""
Trend test and model selection for hourly CCRB complaints, excluding 2023.

Window: 2020-07-01 to 2025-06-30 by CCRB Received Date, with calendar year 2023
removed (the year of the level jump). That leaves two segments:
    pre  = Jul 2020 - Dec 2022 (30 months)
    post = Jan 2024 - Jun 2025 (18 months)

Every model is a count regression of complaints per clock hour with controls for
    * hourly and daily pattern : hour-of-week (168 levels: hour x weekday)
    * yearly pattern           : month of year
    * holidays                 : NYC office-closure day, next/previous business day,
                                 informal days (Christmas Eve, New Year's Eve,
                                 day after Thanksgiving), and closure x business hours
and differs only in the trend term:
    T0 none | T1 linear | T2 step (post vs pre) | T3 step + common slope
    T4 separate slope in each segment | T5 cubic B-spline (5 df)

Comparisons
    * AIC / BIC on the full fit (negative binomial, alpha re-estimated per model)
    * Likelihood-ratio tests between nested trend specifications
    * Trend coefficients with day-clustered standard errors (hours in the same
      day are not independent because complaints arrive in bursts)
    * Out-of-sample check: fit through Dec 2024, predict Jan-Jun 2025
    * Family check: Poisson vs negative binomial
    * Control checks: hour-of-week vs hour + weekday, month dummies vs Fourier
      terms, holiday terms with vs without the business-hours interaction

Usage:
    python trend_model.py data/ccrb_complaints.csv
Outputs: output/trend_model/
"""

from __future__ import annotations

import argparse
import gc
import warnings
from types import SimpleNamespace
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

from ccrb_timeseries import has_clock_time, load_data
from holiday_analysis import holiday_calendar

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "output" / "trend_model"
BLUE, RED, GREEN, GREY = "#4C72B0", "#C44E52", "#55A868", "#888888"
sns.set_theme(style="whitegrid", context="notebook")

START, END, DROP_YEAR = "2020-07-01", "2025-06-30", 2023
TEST_START = "2025-01-01"  # held-out months for the out-of-sample check

HOLIDAY = ("closure + closure:bizhrs + after_closure + before_closure + C(informal, Treatment('none'))")
CONTROLS = f"C(how) + C(month) + {HOLIDAY}"
TRENDS = {
    "T0 no trend": "",
    "T1 linear": " + t",
    "T2 step": " + post",
    "T3 step + linear": " + post + t",
    "T4 separate slopes": " + post + t_pre + t_post",
    "T5 spline (5 df)": " + bs(t, df=5, lower_bound=0, upper_bound=5.01)",  # cubic B-spline over the full window
}


# --------------------------------------------------------------------------- #
def build_hourly(df: pd.DataFrame) -> pd.DataFrame:
    t = df["CCRB Received Date"].dropna()
    t = t[(t >= START) & (t < pd.Timestamp(END) + pd.Timedelta(days=1))]
    t = t[has_clock_time(t)]
    idx = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")
    h = pd.DataFrame({"y": t.dt.floor("h").value_counts().reindex(idx, fill_value=0)}, index=idx)

    cal = holiday_calendar(START, END)
    day = h.index.normalize()
    for c in ["closure", "after_closure", "before_closure"]:
        h[c] = cal[c].reindex(day).astype(int).to_numpy()
    h["informal"] = cal["informal_name"].reindex(day).fillna("none").to_numpy()

    h["hour"], h["weekday"], h["month"] = h.index.hour, h.index.dayofweek, h.index.month
    h["how"] = h["weekday"] * 24 + h["hour"]                       # hour of week, 0..167
    h["bizhrs"] = h["hour"].between(8, 17).astype(int)              # 08:00-17:59
    h["date"] = day
    h = h[h.index.year != DROP_YEAR].copy()

    h["t"] = (h.index - pd.Timestamp(START)) / pd.Timedelta(days=365.25)   # years since start
    h["post"] = (h.index.year >= 2024).astype(int)
    brk = (pd.Timestamp("2024-01-01") - pd.Timestamp(START)) / pd.Timedelta(days=365.25)
    h["t_pre"] = np.where(h["post"] == 0, h["t"], 0.0)
    h["t_post"] = np.where(h["post"] == 1, h["t"] - brk, 0.0)
    doy = h.index.dayofyear / 365.25
    for k in (1, 2):
        h[f"sin{k}"], h[f"cos{k}"] = np.sin(2 * np.pi * k * doy), np.cos(2 * np.pi * k * doy)
    return h


def estimate_alpha(formula: str, data: pd.DataFrame) -> float:
    """NB2 dispersion by the Cameron-Trivedi auxiliary regression on a Poisson fit."""
    mu = smf.glm(formula, data, family=sm.families.Poisson()).fit().fittedvalues
    aux = ((data["y"] - mu) ** 2 - data["y"]) / mu
    return float(max(1e-4, sm.OLS(aux, mu).fit().params.iloc[0]))


def fit(formula: str, data: pd.DataFrame, family="nb", cluster=True, keep_model=False):
    if family == "poisson":
        fam, alpha = sm.families.Poisson(), np.nan
    else:
        alpha = estimate_alpha(formula, data)
        fam = sm.families.NegativeBinomial(alpha=alpha)
    model = smf.glm(formula, data, family=fam)
    full = model.fit()
    # Keep only what is used later; full results objects hold copies of the design matrix
    res = SimpleNamespace(params=full.params, pvalues=full.pvalues, llf=full.llf, df_model=full.df_model,
                          df_resid=full.df_resid, deviance=full.deviance, null_deviance=full.null_deviance,
                          fittedvalues=full.fittedvalues, resid_pearson=full.resid_pearson,
                          predict=None, _model=None)
    if keep_model:
        res.predict = full.predict
        res._keep = full
    robust = res
    if cluster:
        rb = model.fit(cov_type="cluster", cov_kwds={"groups": data["date"].factorize()[0]})
        robust = SimpleNamespace(params=rb.params, pvalues=rb.pvalues, ci=rb.conf_int())
        robust.conf_int = lambda ci=robust.ci: ci
        del rb
    k = full.df_model + 1 + (0 if family == "poisson" else 1)       # +1 for alpha
    aic = -2 * full.llf + 2 * k
    bic = -2 * full.llf + np.log(len(data)) * k
    if not keep_model:
        del full, model
        gc.collect()
    return {"res": res, "robust": robust, "alpha": alpha, "llf": res.llf, "k": int(k), "aic": aic, "bic": bic}


def nb_loglik(y, mu, alpha):
    r = 1 / alpha
    return (stats.nbinom.logpmf(y, r, r / (r + mu))).sum()


# --------------------------------------------------------------------------- #
def main(path: str):
    OUT.mkdir(parents=True, exist_ok=True)
    h = build_hourly(load_data(path))
    lines = [f"Hourly trend models, {START} to {END}, excluding {DROP_YEAR}",
             f"Hours: {len(h):,}; complaints: {h['y'].sum():,}; "
             f"pre (Jul 2020-Dec 2022) mean/hr={h.loc[h.post == 0, 'y'].mean():.3f}, "
             f"post (Jan 2024-Jun 2025) mean/hr={h.loc[h.post == 1, 'y'].mean():.3f}", ""]

    # ---------- 1. Trend specifications ---------- #
    fits = {name: fit("y ~ " + CONTROLS + tr, h) for name, tr in TRENDS.items()}
    table = pd.DataFrame({n: {"params": f["k"], "log_lik": f["llf"], "AIC": f["aic"], "BIC": f["bic"],
                              "alpha": f["alpha"]} for n, f in fits.items()}).T
    table["dAIC"] = table["AIC"] - table["AIC"].min()
    table["dBIC"] = table["BIC"] - table["BIC"].min()
    table["AIC_weight"] = np.exp(-0.5 * table["dAIC"]) / np.exp(-0.5 * table["dAIC"]).sum()

    # Out-of-sample: train through Dec 2024, test Jan-Jun 2025
    train, test = h[h.index < TEST_START], h[h.index >= TEST_START]
    oos = {}
    for name, tr in TRENDS.items():
        f = fit("y ~ " + CONTROLS + tr, train, cluster=False, keep_model=True)
        mu = f["res"].predict(test)
        del f["res"]._keep
        gc.collect()
        monthly = pd.DataFrame({"obs": test["y"], "pred": mu}).resample("MS").sum()
        oos[name] = {"test_loglik": nb_loglik(test["y"].to_numpy(), mu.to_numpy(), f["alpha"]),
                     "pred_total": mu.sum(), "obs_total": test["y"].sum(),
                     "monthly_MAPE_%": (abs(monthly.pred - monthly.obs) / monthly.obs).mean() * 100}
    oos = pd.DataFrame(oos).T
    table = table.join(oos)
    lines += ["TREND SPECIFICATIONS (all include hour-of-week, month, holiday controls; NB family)",
              table.round(3).to_string(), ""]

    # Likelihood-ratio tests (nested)
    lr_rows = []
    for full, red in [("T1 linear", "T0 no trend"), ("T2 step", "T0 no trend"), ("T3 step + linear", "T2 step"),
                      ("T3 step + linear", "T1 linear"), ("T4 separate slopes", "T3 step + linear"),
                      ("T4 separate slopes", "T2 step")]:
        lr = 2 * (fits[full]["llf"] - fits[red]["llf"])
        df_ = fits[full]["k"] - fits[red]["k"]
        lr_rows.append({"full": full, "reduced": red, "LR": lr, "df": df_, "p_value": stats.chi2.sf(lr, df_)})
    lr_tab = pd.DataFrame(lr_rows)
    lines += ["LIKELIHOOD-RATIO TESTS (alpha differs slightly between models, so these are approximate)",
              lr_tab.to_string(index=False, float_format=lambda x: f"{x:.4g}"), ""]

    # Trend coefficients, day-clustered SEs
    coef_rows = []
    for name in ["T1 linear", "T2 step", "T3 step + linear", "T4 separate slopes"]:
        r = fits[name]["robust"]
        for term in ["t", "post", "t_pre", "t_post"]:
            if term in r.params:
                lo, hi = r.conf_int().loc[term]
                coef_rows.append({"model": name, "term": term, "rate_ratio": np.exp(r.params[term]),
                                  "ci_low": np.exp(lo), "ci_high": np.exp(hi), "p_cluster": r.pvalues[term],
                                  "p_naive": fits[name]["res"].pvalues[term]})
    coefs = pd.DataFrame(coef_rows)
    lines += ["TREND TERMS (rate ratio per year for slopes, post/pre for the step; 95% CI and p from "
              "day-clustered SEs)", coefs.to_string(index=False, float_format=lambda x: f"{x:.4g}"), ""]

    # ---------- 2. Family and control checks on the selected trend ---------- #
    best = table["BIC"].idxmin()
    tr = TRENDS[best]
    checks = {
        "Selected model (NB)": fits[best],
        "Poisson family": fit("y ~ " + CONTROLS + tr, h, family="poisson", cluster=False),
        "hour + weekday (no interaction)": fit("y ~ C(hour) + C(weekday) + C(month) + " + HOLIDAY + tr, h, cluster=False),
        "Fourier yearly (2 pairs) instead of month": fit(
            "y ~ C(how) + sin1 + cos1 + sin2 + cos2 + " + HOLIDAY + tr, h, cluster=False),
        "no month / yearly term": fit("y ~ C(how) + " + HOLIDAY + tr, h, cluster=False),
        "holiday without business-hours interaction": fit(
            "y ~ C(how) + C(month) + closure + after_closure + before_closure + C(informal, Treatment('none'))" + tr,
            h, cluster=False),
        "no holiday terms": fit("y ~ C(how) + C(month)" + tr, h, cluster=False),
    }
    chk = pd.DataFrame({n: {"params": f["k"], "AIC": f["aic"], "BIC": f["bic"]} for n, f in checks.items()}).T
    chk["dAIC_vs_selected"] = chk["AIC"] - chk.loc["Selected model (NB)", "AIC"]
    chk["dBIC_vs_selected"] = chk["BIC"] - chk.loc["Selected model (NB)", "BIC"]
    lines += [f"CONTROL AND FAMILY CHECKS (trend = {best}); positive dAIC/dBIC = worse than selected",
              chk.round(1).to_string(), ""]

    sel = fits[best]
    res = sel["res"]
    pearson = res.resid_pearson
    acf = [pd.Series(pearson).autocorr(lag) for lag in (1, 24, 168)]
    dev_r2 = 1 - res.deviance / res.null_deviance
    lines += [f"SELECTED MODEL: {best}",
              f"alpha={sel['alpha']:.3f}, deviance pseudo-R2={dev_r2:.3f}, "
              f"Pearson chi2/df={(pearson ** 2).sum() / res.df_resid:.2f}",
              f"Pearson residual autocorrelation: lag1={acf[0]:.3f}, lag24={acf[1]:.3f}, lag168={acf[2]:.3f}", ""]

    # Within-segment trends, each segment fit on its own
    seg_rows = []
    for label, mask in [("pre: Jul 2020-Dec 2022", h.post == 0), ("post: Jan 2024-Jun 2025", h.post == 1)]:
        s = h[mask]
        f = fit("y ~ " + CONTROLS + " + t", s)
        r = f["robust"]
        lo, hi = r.conf_int().loc["t"]
        seg_rows.append({"segment": label, "rate_ratio_per_year": np.exp(r.params["t"]), "ci_low": np.exp(lo),
                         "ci_high": np.exp(hi), "p_cluster": r.pvalues["t"]})
    seg = pd.DataFrame(seg_rows)
    lines += ["WITHIN-SEGMENT TREND (each segment modelled separately, same controls)",
              seg.to_string(index=False, float_format=lambda x: f"{x:.4g}"), ""]

    # ---------- 3. Final candidates: trend x yearly-seasonality form ---------- #
    yearly_forms = {"month dummies": "C(month) + ", "Fourier 2 pairs": "sin1 + cos1 + sin2 + cos2 + ", "none": ""}
    final_rows = []
    for tname in ["T2 step", "T3 step + linear", "T4 separate slopes"]:
        for ylab, yterm in yearly_forms.items():
            formula = "y ~ C(how) + " + yterm + HOLIDAY + TRENDS[tname]
            a = fit(formula, h, cluster=False)
            o = fit(formula, train, cluster=False, keep_model=True)
            mu = o["res"].predict(test)
            del o["res"]._keep
            m = pd.DataFrame({"obs": test["y"], "pred": mu}).resample("MS").sum()
            final_rows.append({"trend": tname, "yearly": ylab, "params": a["k"], "AIC": a["aic"], "BIC": a["bic"],
                               "test_loglik": nb_loglik(test["y"].to_numpy(), mu.to_numpy(), o["alpha"]),
                               "monthly_MAPE_%": (abs(m.pred - m.obs) / m.obs).mean() * 100})
            gc.collect()
    final = pd.DataFrame(final_rows)
    final["dAIC"] = final["AIC"] - final["AIC"].min()
    final["dBIC"] = final["BIC"] - final["BIC"].min()
    final = final.sort_values("BIC")
    lines += ["FINAL CANDIDATES (hour-of-week + holiday controls; trend x yearly-seasonality form)",
              final.to_string(index=False, float_format=lambda x: f"{x:.1f}"), ""]

    rec_formula = "y ~ C(how) + " + HOLIDAY + TRENDS["T4 separate slopes"]
    rec = fit(rec_formula, h)
    rr = rec["robust"]
    ci = rr.conf_int()
    keep = ["post", "t_pre", "t_post", "closure", "closure:bizhrs", "after_closure", "before_closure"] + \
        [i for i in rr.params.index if i.startswith("C(informal")]
    rec_tab = pd.DataFrame({"rate_ratio": np.exp(rr.params[keep]), "ci_low": np.exp(ci.loc[keep, 0]),
                            "ci_high": np.exp(ci.loc[keep, 1]), "p_cluster": rr.pvalues[keep]})
    rres = rec["res"]
    lines += ["RECOMMENDED MODEL: negative binomial, " + rec_formula,
              f"alpha={rec['alpha']:.3f}, AIC={rec['aic']:.1f}, BIC={rec['bic']:.1f}, "
              f"deviance pseudo-R2={1 - rres.deviance / rres.null_deviance:.3f}",
              "Key terms (rate ratios; slopes per year; day-clustered 95% CI):",
              rec_tab.to_string(float_format=lambda x: f"{x:.4g}"), ""]
    final.to_csv(OUT / "final_candidates.csv", index=False)
    rec_tab.to_csv(OUT / "recommended_model_terms.csv")

    # ---------- Save ---------- #
    (OUT / "trend_model_results.txt").write_text("\n".join(lines))
    table.to_csv(OUT / "trend_model_comparison.csv")
    lr_tab.to_csv(OUT / "trend_lr_tests.csv", index=False)
    coefs.to_csv(OUT / "trend_coefficients.csv", index=False)
    chk.to_csv(OUT / "control_checks.csv")
    seg.to_csv(OUT / "within_segment_trends.csv", index=False)
    print("\n".join(lines))

    # ---------- Figures ---------- #
    # Adjusted monthly level: observed / expected-without-trend, by month
    # Figures use the recommended controls (hour-of-week + holidays, no month term) so the
    # trend lines are not distorted by month dummies absorbing part of the trend
    fig_fits = {n: fit("y ~ C(how) + " + HOLIDAY + TRENDS[n], h, cluster=False)
                for n in ["T0 no trend", "T1 linear", "T2 step", "T4 separate slopes"]}
    f0 = fig_fits["T0 no trend"]["res"]
    h["exp_no_trend"] = f0.fittedvalues
    mon = h[["y", "exp_no_trend"]].resample("MS").sum()
    mon = mon[mon["y"] > 0]
    mon["adj_index"] = mon["y"] / mon["exp_no_trend"]
    fig, ax = plt.subplots(figsize=(13, 5))
    for seg_post, c in [(0, BLUE), (1, BLUE)]:
        s = mon[(mon.index.year >= 2024) == bool(seg_post)]
        ax.plot(s.index, s["adj_index"], marker="o", color=c, lw=1.5)
    for name, c, ls in [("T2 step", RED, "-"), ("T4 separate slopes", GREEN, "--"), ("T1 linear", GREY, ":")]:
        fv = fig_fits[name]["res"].fittedvalues
        m = pd.DataFrame({"fit": fv, "exp": f0.fittedvalues}).resample("MS").sum()
        m = m.loc[mon.index]
        for post in (0, 1):
            s = m[(m.index.year >= 2024) == bool(post)]
            ax.plot(s.index, s["fit"] / s["exp"], color=c, ls=ls, lw=2, label=name if post == 0 else None)
    ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"), color="#DDDDDD", alpha=0.6)
    ax.text(pd.Timestamp("2023-07-01"), ax.get_ylim()[1] * 0.97, "2023\nexcluded", ha="center", va="top", fontsize=9)
    ax.set(title="Complaint level after removing hour-of-week and holiday effects (monthly)",
           ylabel="Observed / expected (no-trend model)")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(OUT / "t01_adjusted_level_and_trend_fits.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), sharey=True)
    t = final.assign(label=final["trend"] + "  |  yearly: " + final["yearly"]).set_index("label")
    rec_label = "T4 separate slopes  |  yearly: none"
    colors = [GREEN if i == rec_label else BLUE for i in t.index]
    for ax, col, title, fmt in [
            (axes[0], "dBIC", "BIC difference from best (lower is better)", "{:.1f}"),
            (axes[1], "dAIC", "AIC difference from best (lower is better)", "{:.1f}"),
            (axes[2], "monthly_MAPE_%", "Out-of-sample error, Jan-Jun 2025 (monthly MAPE %)", "{:.1f}%")]:
        ax.barh(t.index, t[col], color=colors)
        ax.set(title=title, xlabel=col)
        for i, v in enumerate(t[col]):
            ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Final candidates (hour-of-week + holiday controls); green = recommended", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "t02_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Residual diagnostics for the recommended model
    res, pearson, best = rec["res"], rec["res"].resid_pearson, "recommended: T4, no yearly term"
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    daily = pd.DataFrame({"y": h["y"], "mu": res.fittedvalues}).resample("D").sum()
    daily = daily[daily.index.year != DROP_YEAR]
    axes[0].scatter(daily["mu"], daily["y"], s=6, alpha=0.4, color=BLUE)
    lim = max(daily["mu"].max(), daily["y"].max())
    axes[0].plot([0, lim], [0, lim], color=RED, lw=1)
    axes[0].set(title=f"Daily observed vs fitted ({best})", xlabel="Fitted", ylabel="Observed")
    from statsmodels.graphics.tsaplots import plot_acf
    plot_acf(pd.Series(pearson.to_numpy()), lags=192, ax=axes[1], markersize=2, title="ACF of Pearson residuals (hourly)")
    pr = pd.Series(pearson.to_numpy(), index=h.index).resample("MS").mean()
    pr = pr[pr.index.year != DROP_YEAR]
    axes[2].bar(pr.index, pr.values, width=20, color=BLUE)
    axes[2].axhline(0, color="#333", lw=0.8)
    axes[2].set(title="Mean Pearson residual by month (no leftover trend = flat)", ylabel="Mean residual")
    fig.tight_layout()
    fig.savefig(OUT / "t03_selected_model_diagnostics.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures to {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    main(p.parse_args().csv)
