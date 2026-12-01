# CCRB Complaints: Time Series Analysis

Reproducible Python analysis of NYC Civilian Complaint Review Board data
([dataset 2mby-ccnw](https://data.cityofnewyork.us/Public-Safety/Civilian-Complaint-Review-Board-Complaints-Against/2mby-ccnw/about_data)).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Export the dataset as CSV from NYC Open Data and save it to `data/` (CSV files there are git-ignored).

## Run
```bash
python ccrb_timeseries.py data/ccrb_complaints.csv --group-col "Borough Of Incident Occurrence"
```
Defaults: monthly counts by `CCRB Received Date`, January 2000 to June 2025.

## Data caveats
- The file has one row per complaint and includes **closed complaints only**. Cases take a median of
  125 days to close (95% within ~500), so recent months are undercounted. The default window
  therefore ends 2025-06-30 (`00_data_completeness.png` shows why).
- `Incident Date` is blank or year-only (`2023-__-__`) for ~1.9% of rows, and has a few pre-2000 dates.
Options: `--freq` (D, W, MS, QS), `--start/--end`, `--group-col` (e.g. borough), `--id-col` (count distinct complaints instead of rows).

Figures are written to `output/`: data completeness check, line + rolling mean, scatter with trend, lag scatter, monthly
seasonal profile, classical decomposition, STL decomposition, ACF/PACF, grouped series, and an
interactive Plotly HTML chart. An ADF stationarity test is printed.

Calendar patterns by received date (`09`–`14` charts, `table_*.csv`): hour of day, day of week
(average per day), month of year (average per month), complaints per year, and heatmaps of
day × hour and year × month. About 21% of received dates (mostly before 2017) are stamped
exactly 12:00:00 AM, meaning no time was recorded; these are left out of the hour-of-day views only.

## Hourly analysis (July 2020 – June 2025)
```bash
python hourly_analysis.py data/ccrb_complaints.csv
```
Builds a series of complaints received per clock hour (43,824 hours, zero-filled) and writes to
`output/hourly/`: hour-of-day profiles, classical, STL (24h) and MSTL (24h + 168h) decompositions,
ACF/PACF, and a negative binomial model of hourly counts. Test results are in `statistical_tests.csv`
and `statistical_tests.txt`: ADF, KPSS, chi-square goodness of fit, Kruskal-Wallis, chi-square
independence (year × hour, weekend × hour), Ljung-Box, Shapiro-Wilk, seasonal/trend strength,
dispersion index and likelihood-ratio tests. Runtime is about 2 minutes.

## Holiday analysis
```bash
python holiday_analysis.py data/ccrb_complaints.csv                                        # Jul 2020 – Jun 2025
python holiday_analysis.py data/ccrb_complaints.csv --start 2000-01-01 --end 2025-06-30    # robustness check
```
Uses the `holidays` package (US + NY, observed dates) for the 13 NYC government holidays, plus Christmas Eve,
New Year's Eve and the day after Thanksgiving. Daily negative binomial models (weekday + month + year +
holiday terms) for both received date (intake) and incident date, an event study of days −7 to +7, a
holiday-week displacement check, Mann-Whitney U tests and likelihood-ratio tests. Results are written to
`output/holidays_<start>_<end>/` (`holiday_results.txt` has everything in one place).

## Trend model (Jul 2020 – Jun 2025, excluding 2023)
```bash
python trend_model.py data/ccrb_complaints.csv
```
Negative binomial models of hourly complaints received, controlling for hour of week (168 levels), holidays
(closure day, closure × business hours, adjacent business days, informal holidays) and, optionally, yearly
seasonality. Compares trend forms (none, linear, step, step + linear, separate slopes per segment, B-spline)
by AIC/BIC, likelihood-ratio tests, day-clustered standard errors and an out-of-sample test on Jan–Jun 2025.
Results: `output/trend_model/trend_model_results.txt`. Runtime is several minutes and peaks at about 2 GB of memory.
