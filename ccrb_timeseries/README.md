# CCRB complaints: time-series analysis

Replication code for the analysis of NYC Civilian Complaint Review Board
complaints against police officers. Full annotated code and results are in
`CCRB_TimeSeries_Analysis_Code.docx`.

## Run order

Run from this folder, after `pip install -r requirements.txt`:

```bash
python step1_clean_data.py                  # drop incomplete and pre-2000 dates
python step2_plot_incidents.py              # hourly scatterplot (Fig. 1)
python step3_daily_scatter.py               # daily counts + scatterplot (Fig. 2)
python step4_holiday_analysis.py            # holiday effects, actual dates (Figs. 3-4)
python step4_holiday_analysis.py observed   # same, observed dates (for Step 5)
python step5_actual_vs_observed.py          # actual vs. observed comparison (Fig. 5)
python step6_holiday_markers.py             # model-ready holiday indicators
python step7_exploratory_plots.py           # trend, seasonality, cycles, anomalies, shifts (Figs. 6-8)
python step8_acf_pacf.py                    # drop incomplete months; ACF/PACF (Fig. 9)
python step9_decomposition.py               # additive MSTL decomposition (Figs. 10-12)
python step10_log_decomposition.py          # log-scale (multiplicative) decomposition and comparison (Figs. 13-14)
python step11_classical_multiplicative.py    # classical multiplicative decomposition and method comparison (Figs. 15-16)
python step12_count_regression.py           # Poisson vs negative binomial count regression (Figs. 17-18)
python step13_model_evaluation.py           # accuracy, prediction intervals, residual diagnostics (Figs. 19-20)
python step14_spline_level.py               # spline level vs segments comparison (Figs. 21-22; ~4 min)
python step15_overfitting_check.py          # overfitting check for model E vs A
python step16_model_E_equation.py           # model E equations (Fig. 23) and full coefficient table
python step17_model_E_fit_plot.py           # model E fitted line over the raw data (Fig. 24)
python step18_forecast_backtest.py          # rolling-origin forecast backtest of 6 models (Fig. 25; ~11 min with --rerun)
python step19_forecast_model.py             # recommended forecasting model, equations, forecast to 31 Dec 2026 (Figs. 26-27)
python presentation/build_presentation.py  # PowerPoint deck from the template (CCRB_TimeSeries_Presentation.pptx)
```

## Project decisions

| # | Decision | Reason |
|---|---|---|
| 1 | Remove records with a blank or partial Incident Date (756 rows). | They cannot be placed on a day. |
| 2 | Remove records dated before 1 January 2000 (207 rows). | Too sparse before 2000. |
| 3 | From Step 3 on, use only the Incident Date field. | Analysis is at the daily level. |
| 4 | **Mark holidays on their actual calendar date, never the observed weekday, for all modelling.** Use `data/holiday_markers.csv`. | Step 5: effects follow the actual date (New Year's Day +126% on the actual weekend date vs. -19% on the observed weekday). Observed dates would dilute the real effects. |
| 5 | **Drop September-October 2026; the modelling series ends 31 August 2026** (`data/daily_series_model.csv`). | Complaints for recent incidents are still being filed: Oct 2026 averages 3.6/day vs. 8.2 in Oct 2025. |
| 6 | **Use the log-scale (multiplicative) MSTL decomposition as the preferred decomposition** (Step 10, `data/decomposition_components_log.csv`). | Steps 9-11: its weekly and yearly effects stay stable in % as the level changes (swing-level correlation 0.50 vs 0.89 additive), it fits both cycles with a smooth trend, and its holiday effects match Step 4. The classical method's fixed pattern and moving-average trend fit worst. Limits: noise is count-like, not proportional, and factors are noisier at low counts - handled next with a count regression. |
| 7 | **Model E is the preferred explanatory model: negative binomial with level segments + a 12-month spline, weekday (with a post-July-2020 change), 3 Fourier pairs, actual-date holidays, around-holiday terms and events** (Steps 12-15). | Step 14: best BIC (-173 vs segments), best out-of-sample MAE (3.38), well-calibrated intervals, two-thirds less residual autocorrelation, unchanged effects. Step 15: low overfitting risk for the effects; its out-of-sample edge over segments alone is negligible, so its fine month-to-month level wiggles (especially near change points) should not be interpreted. |
| 8 | **For prediction, use the NB multiplier model (model E adapted for forecasting)**: recency-weighted negative binomial calendar multipliers x a recent level from the last 56 days (Steps 18-19). | Step 18 rolling-origin backtest (139 origins, 2016-2026): best at every horizon on MAE, RMSE and weekly/monthly totals, with well-calibrated 95% intervals; beats SARIMAX, LightGBM, ETS and seasonal naive. |
