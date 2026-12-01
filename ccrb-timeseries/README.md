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
