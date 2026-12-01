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
python ccrb_timeseries.py data/ccrb_complaints.csv --date-col "Incident Date" --freq MS
```
Options: `--freq` (D, W, MS, QS), `--start/--end`, `--group-col` (e.g. borough), `--id-col` (count distinct complaints instead of rows).

Figures are written to `output/`: line + rolling mean, scatter with trend, lag scatter, monthly
seasonal profile, classical decomposition, STL decomposition, ACF/PACF, grouped series, and an
interactive Plotly HTML chart. An ADF stationarity test is printed.
