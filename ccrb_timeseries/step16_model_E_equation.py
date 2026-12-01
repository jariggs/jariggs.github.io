"""
Step 16 - Mathematical representation of model E, with its estimates.

Input : data/daily_series_model.csv, data/count_model_design.csv (Step 12)
Output: data/model_E_coefficients.csv   (every coefficient, SE, rate ratio)
        fig23_model_E_equation.png      (typeset equations)

Model E (Steps 12-15): negative binomial (NB2) regression with a log link.

    Y_t ~ NegBin(mu_t, alpha),  Var(Y_t) = mu_t + alpha * mu_t^2

    log mu_t = b0                                     intercept
             + sum_s  gamma_s * Seg_s(t)              level segments (9)
             + sum_j  theta_j * B_j(t)                level spline (30)
             + sum_d (delta_d + delta*_d * P_t) * D_d(t)   weekday (6+6)
             + sum_k [a_k sin(2 pi k tau_t / 365.25)
                      + b_k cos(2 pi k tau_t / 365.25)]   yearly cycle (6)
             + sum_h  eta_h * H_h(t)                  holidays (17)
             + sum_r  lambda_r * A_r(t)               around holidays (4)
             + sum_e  omega_e * E_e(t)                events (3)

The script refits model E exactly as in Step 14, saves all coefficients
with standard errors (larger of HAC and model-based, as in Step 12), and
renders the equations as an image for the Word document.
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Refit model E (same design as Step 14)
# ---------------------------------------------------------------------------
y = pd.read_csv("data/daily_series_model.csv", parse_dates=["date"],
                index_col="date")["incidents"].asfreq("D")
X = pd.read_csv("data/count_model_design.csv", parse_dates=["date"],
                index_col="date").reindex(y.index)
t = np.arange(len(y))                       # days since 1 Jan 2000
n_spline = int(round(len(y) / 30.44 / 12)) + 3          # = 30 basis functions
B = dmatrix(f"bs(t, df={n_spline}, degree=3, include_intercept=False) - 1",
            {"t": t}, return_type="dataframe")
B.index = y.index
B.columns = [f"level spline {i + 1}" for i in range(B.shape[1])]
XE = pd.concat([X, B], axis=1)

m = sm.NegativeBinomial(y, XE, loglike_method="nb2").fit(disp=0, maxiter=1000)
h = sm.NegativeBinomial(y, XE, loglike_method="nb2").fit(
    disp=0, maxiter=1000, start_params=m.params.values,
    cov_type="HAC", cov_kwds={"maxlags": 7})
se = np.maximum(h.bse, m.bse)

def block(name):
    if name == "const": return "Intercept"
    if name == "alpha": return "Dispersion"
    for p, lab in [("level spline", "Level spline"), ("level:", "Level segment"),
                   ("weekday post-2020", "Weekday change from Jul 2020"),
                   ("weekday", "Weekday"), ("yearly", "Yearly cycle"),
                   ("holiday", "Holiday"), ("around", "Around holiday"),
                   ("event", "Event")]:
        if name.startswith(p): return lab

coef = pd.DataFrame({"block": [block(c) for c in m.params.index],
                     "coefficient": m.params, "std_error": se,
                     "rate_ratio": np.exp(m.params)})
coef.loc["alpha", "rate_ratio"] = np.nan
coef.index.name = "term"
coef.to_csv("data/model_E_coefficients.csv", float_format="%.5f")
counts = coef["block"].value_counts()
print(counts.to_string())
print(f"Total parameters: {len(coef)}  (n = {len(y):,} days)")
print(f"alpha = {m.params['alpha']:.4f}, intercept = {m.params['const']:.4f} "
      f"(exp = {np.exp(m.params['const']):.2f} incidents/day)")
knots = np.linspace(0, len(y) - 1, n_spline - 3 + 2)[1:-1]
print(f"Spline: cubic B-spline, {n_spline} basis functions, "
      f"{n_spline - 3} interior knots, about every "
      f"{np.diff(knots).mean() / 30.44:.1f} months")

# ---------------------------------------------------------------------------
# 2. Typeset the equations (matplotlib mathtext)
# ---------------------------------------------------------------------------
a = m.params["alpha"]
# (math, label shown to the right, font size); headings have no label
rows = [
    (r"$\mathbf{Distribution}$", "", 14),
    (r"$Y_t \mid \mathbf{x}_t \;\sim\; \mathrm{NegBin}(\mu_t,\ \alpha), \qquad "
     r"\mathrm{E}[Y_t]=\mu_t, \qquad \mathrm{Var}[Y_t]=\mu_t+\alpha\,\mu_t^{2}$",
     "incidents on day t", 15),
    (r"$P(Y_t=y)=\frac{\Gamma(y+\alpha^{-1})}{\Gamma(\alpha^{-1})\;y!}"
     r"\left(\frac{\alpha^{-1}}{\alpha^{-1}+\mu_t}\right)^{\alpha^{-1}}"
     r"\left(\frac{\mu_t}{\alpha^{-1}+\mu_t}\right)^{y}$", "y = 0, 1, 2, ...", 15),
    (r"$\mathbf{Mean\ (log\ link)}$", "", 14),
    (r"$\log\mu_t \;=\; \beta_0$", "intercept", 15),
    (r"$\qquad\quad +\; \sum_{s=2}^{10}\gamma_s\,S_{s}(t) \;+\; \sum_{j=1}^{30}\theta_j\,B_j(t)$",
     "level: 9 segment steps + cubic B-spline", 15),
    (r"$\qquad\quad +\; \sum_{d=\mathrm{Tue}}^{\mathrm{Sun}}\left(\delta_d+\delta^{*}_{d}\,P_t\right)D_{d}(t)$",
     "weekday vs Monday, changing from Jul 2020", 15),
    (r"$\qquad\quad +\; \sum_{k=1}^{3}\left[a_k\sin\left(\frac{2\pi k\,\tau_t}{365.25}\right)"
     r"+ b_k\cos\left(\frac{2\pi k\,\tau_t}{365.25}\right)\right]$", "yearly cycle (Fourier)", 15),
    (r"$\qquad\quad +\; \sum_{h=1}^{17}\eta_h\,H_{h}(t) \;+\; \sum_{r=1}^{4}\lambda_r\,A_{r}(t)$",
     "holidays + days around holidays", 15),
    (r"$\qquad\quad +\; \sum_{e=1}^{3}\omega_e\,E_{e}(t)$", "one-off events", 15),
    (r"$\mathbf{Interpretation}$", "", 14),
    (r"$e^{\eta_h},\ e^{\lambda_r},\ e^{\omega_e}$ = multiplier on the expected count;"
     r"$\ \ e^{\delta_d}$ (and $e^{\delta_d+\delta^{*}_d}$ from Jul 2020) = weekday $d$ vs Monday", "", 13),
    (rf"$\hat\alpha = {a:.4f}$  (variance $\approx \mu + {a:.3f}\,\mu^2$),   "
     rf"$n$ = {len(y):,} days,   $p$ = {len(coef)} parameters (incl. $\alpha$)", "", 13),
]
fig = plt.figure(figsize=(14, 10.5))
yv = 0.975
for text, label, size in rows:
    fig.text(0.02, yv, text, fontsize=size, va="top")
    if label:
        fig.text(0.98, yv, label, fontsize=11, va="top", ha="right",
                 color="#4b5563", style="italic")
    yv -= (0.06 if size == 14 else (0.095 if ("frac" in text or "sum" in text) else 0.07)) * 9.3 / 10.5
fig.savefig("fig23_model_E_equation.png", dpi=170)
print("Saved fig23_model_E_equation.png")
