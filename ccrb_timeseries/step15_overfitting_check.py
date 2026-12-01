"""
Step 15 - How likely is model E (segments + 12-month spline) to be overfitted?

Input : data/daily_series_model.csv, data/count_model_design.csv (Step 12),
        data/level_model_cv_predictions.csv (Step 14), data/change_points.csv
Output: data/overfitting_check.csv

Checks, model E against model A (segments only):
  1. Data per parameter.
  2. In-sample vs out-of-sample MAE: a large gap means the fit does not
     carry over to unseen data.
  3. In-sample MAE vs the noise floor (MAE expected from random count
     variation alone, simulated from the model's own fitted distribution):
     a ratio clearly below 1 means the model is fitting noise.
  4. Quarter-by-quarter out-of-sample comparison: how often E beats A, a
     Wilcoxon signed-rank test of the differences, and whether E's gains
     sit near the change points.
Not covered: design choices made on the full data (change points, events,
around-holiday terms, Fourier order, knot spacing). The cross-validation
cannot detect overfitting from these, so its scores are somewhat
optimistic for both models.
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
from scipy import stats

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)

y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D")
XA = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                 index_col="date").reindex(y.index)
cv = pd.read_csv("data/level_model_cv_predictions.csv", parse_dates=["date"],
                 index_col="date").reindex(y.index)
cps = pd.read_csv("data/change_points.csv", parse_dates=["start"])["start"].iloc[1:]

# Model E design = Step 12 design + the same 12-month spline as Step 14
t = np.arange(len(y))
df = int(round(len(y) / 30.44 / 12)) + 3
B = dmatrix(f"bs(t, df={df}, degree=3, include_intercept=False) - 1",
            {"t": t}, return_type="dataframe")
B.index = y.index
XE = pd.concat([XA, B], axis=1)

rows, abs_err = [], {}
for label, XX, cv_col in [("A. Segments", XA, "A. Segments (Step 12)"),
                          ("E. Segments + 12-month spline", XE,
                           "E. Segments + 12-month spline")]:
    r = sm.NegativeBinomial(y, XX, loglike_method="nb2").fit(disp=0, maxiter=1000)
    mu = np.asarray(r.predict())
    size = 1 / r.params["alpha"]
    sims = stats.nbinom.rvs(size, size / (size + mu[None, :]),
                            size=(200, len(y)), random_state=rng)
    floor = np.abs(sims - mu).mean()
    mae_in = np.abs(y.values - mu).mean()
    abs_err[label] = (y - cv[cv_col]).abs()
    mae_out = abs_err[label].mean()
    rows.append({"model": label, "parameters": len(r.params),
                 "days_per_parameter": len(y) / len(r.params),
                 "MAE_in_sample": mae_in, "MAE_out_of_sample": mae_out,
                 "gap_%": (mae_out / mae_in - 1) * 100,
                 "noise_floor_MAE": floor, "in_sample_over_floor": mae_in / floor})
check = pd.DataFrame(rows).set_index("model")

# Quarter-by-quarter: E minus A out-of-sample MAE (negative = E better)
quarters = y.index.to_period("Q")
diff = (abs_err["E. Segments + 12-month spline"] - abs_err["A. Segments"]).groupby(quarters).mean()
near = pd.Series([min(abs((q.start_time - c).days) for c in cps) <= 180
                  for q in diff.index], index=diff.index)
extra = {
    "quarters_E_better": int((diff < 0).sum()), "quarters_total": len(diff),
    "mean_MAE_difference_E_minus_A": diff.mean(),
    "wilcoxon_p": stats.wilcoxon(diff).pvalue,
    "mean_difference_within_6_months_of_change_point": diff[near].mean(),
    "quarters_near_change_point": int(near.sum()),
    "mean_difference_elsewhere": diff[~near].mean(),
}
check.to_csv("data/overfitting_check.csv", float_format="%.4f")
pd.Series(extra).to_csv("data/overfitting_check.csv", mode="a", header=False,
                        float_format="%.4f")
print(check.round(3).to_string())
for k, v in extra.items():
    print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
