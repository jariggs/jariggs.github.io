"""Builds the Word report (PPI_Advertising_TimeSeries.docx) from the step scripts and figures."""
import subprocess, sys, platform
from importlib.metadata import version
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

def shade(par, fill="F3F4F6"):
    pPr = par._p.get_or_add_pPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill)
    pPr.append(shd)

def code_block(doc, text):
    for line in text.rstrip("\n").split("\n"):
        p = doc.add_paragraph(); shade(p)
        p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
        r = p.add_run(line if line else " "); r.font.name = "Consolas"; r.font.size = Pt(8.5)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        if line.lstrip().startswith("#"):
            r.font.color.rgb = RGBColor(0x2E, 0x7D, 0x32)
    doc.add_paragraph()

doc = Document()
doc.styles["Normal"].font.name = "Calibri"; doc.styles["Normal"].font.size = Pt(11)
doc.add_heading("Time Series Analysis: Producer Price Index for Advertising Agencies", 0)
doc.add_paragraph("Annotated Python code and output, recorded step by step so the analysis can be reproduced.")

doc.add_heading("Data", 1)
for t in [
    "Series: Producer Price Index by Industry: Advertising Agencies (PCU541810541810), U.S. Bureau of Labor Statistics, retrieved from FRED.",
    "Frequency: monthly, not seasonally adjusted.",
    "Period: June 1995 to October 2026 (377 observations, no missing values).",
    "Units: index, June 1995 = 100.",
    "File: data/PCU541810541810.csv",
]:
    doc.add_paragraph(t, style="List Bullet")

doc.add_heading("Software Environment", 1)
doc.add_paragraph(f"Python {platform.python_version()}. Package versions used:")
for pkg in ["pandas", "matplotlib", "statsmodels", "numpy"]:
    doc.add_paragraph(f"{pkg} {version(pkg)}", style="List Bullet")
doc.add_paragraph("Install with:")
code_block(doc, "pip install pandas matplotlib statsmodels numpy")
doc.add_paragraph("Run each script from the project folder (the folder that contains data/ and figures/).")

# ---- Step 1 ----
doc.add_heading("Step 1: Load the Data and Create a Scatterplot", 1)
doc.add_paragraph(
    "This step reads the CSV into a pandas DataFrame indexed by date, sets a monthly "
    "frequency, checks for gaps, prints summary statistics and draws a scatterplot of "
    "the index against time.")
doc.add_heading("Code (step01_scatterplot.py)", 2)
code_block(doc, open("step01_scatterplot.py").read())
doc.add_heading("Console Output", 2)
out = subprocess.run([sys.executable, "step01_scatterplot.py"], capture_output=True, text=True,
                     env={"MPLBACKEND": "Agg", "PATH": ""}, check=True).stdout
code_block(doc, out)
doc.add_heading("Figure 1", 2)
doc.add_picture("figures/fig01_scatterplot.png", width=Inches(6.5))
cap = doc.add_paragraph("Figure 1. Scatterplot of the monthly PPI for advertising agencies, June 1995 to October 2026.")
cap.runs[0].italic = True
doc.add_heading("Observations", 2)
for t in [
    "Upward trend: the index rises from 100.0 to about 154.8, roughly 55% over 31 years (about 1.4% a year).",
    "Step changes: prices often hold flat for several months and then jump, which suggests periodic (often annual) repricing. Visible jumps include October 2000, early 2001, January 2006, January 2014 and October 2014.",
    "Flat stretches: growth stalls around 2007 to 2011, with a slight decline in 2009 during the recession.",
    "2020 drop: the index falls about 1.6% in January 2020 and drifts lower through mid-2020.",
    "2021 to 2022 break: an unusual low reading in October 2021 (134.95) is followed by a sharp rise to about 149 by mid-2022. The extra decimal places from July 2021 onward point to a change in BLS methodology or reporting at that time. This possible structural break should be considered in later modelling.",
    "Variance looks roughly stable over time, so a log transform may not be essential, but the trend means the series is not stationary. Differencing will likely be needed before ARIMA-type modelling.",
]:
    doc.add_paragraph(t, style="List Bullet")

# ---- Step 2 ----
doc.add_heading("Step 2: Annotated Line Plot", 1)
doc.add_paragraph(
    "This step redraws the series as a line and marks the features noted in Step 1: "
    "the long-run trend, the main step jumps, the 2007-2011 stall and 2009 dip, the 2020 "
    "decline, and the 2021-2022 break (the July 2021 change to three-decimal values, the "
    "October 2021 low and the rise to about 149 by mid-2022).")
doc.add_heading("Code (step02_lineplot_annotated.py)", 2)
code_block(doc, open("step02_lineplot_annotated.py").read())
subprocess.run([sys.executable, "step02_lineplot_annotated.py"], env={"MPLBACKEND": "Agg", "PATH": ""}, check=True)
doc.add_heading("Figure 2", 2)
doc.add_picture("figures/fig02_lineplot_annotated.png", width=Inches(6.5))
cap = doc.add_paragraph("Figure 2. Line plot of the monthly PPI for advertising agencies with key features marked. "
    "Red points mark individual months; shaded bands mark periods; the dotted line marks July 2021.")
cap.runs[0].italic = True

def bullets(doc, items):
    for t in items:
        doc.add_paragraph(t, style="List Bullet")

def figure(doc, path, caption):
    doc.add_picture(path, width=Inches(6.5))
    c = doc.add_paragraph(caption); c.runs[0].italic = True

def run_script(name):
    return subprocess.run([sys.executable, name], capture_output=True, text=True,
                          env={"MPLBACKEND": "Agg", "PATH": ""}, check=True).stdout

# ---- Step 3 ----
doc.add_heading("Step 3: Stationarity Tests", 1)
doc.add_paragraph(
    "A stationary series has a constant mean, constant variance and autocorrelation that does "
    "not change over time. ARIMA-type models assume stationarity, so this step checks whether "
    "the PPI is stationary and, if not, which transformation makes it stationary.")
doc.add_paragraph("Tests used:")
bullets(doc, [
    "Augmented Dickey-Fuller (ADF). Null hypothesis: the series has a unit root (not stationary). A p-value below 0.05 is evidence of stationarity.",
    "KPSS. Null hypothesis: the series is stationary. A p-value below 0.05 is evidence against stationarity. Because its null is the opposite of ADF's, the two tests are read together.",
    "Zivot-Andrews. Null hypothesis: unit root. Alternative: stationary around a trend with one structural break, whose date the test estimates. Included because of the 2021-2022 jump.",
    "Visual checks: 12-month rolling mean and standard deviation, and ACF/PACF plots.",
])
doc.add_heading("Code (step03_stationarity.py)", 2)
code_block(doc, open("step03_stationarity.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run_script("step03_stationarity.py"))
figure(doc, "figures/fig03a_rolling_stats.png",
       "Figure 3. 12-month rolling mean and standard deviation of the level (top) and the first difference (bottom).")
figure(doc, "figures/fig03b_acf_pacf.png",
       "Figure 4. ACF and PACF of the level (top) and the first difference (bottom), 36 lags, with 95% confidence bands.")

doc.add_heading("Summary of Stationarity Findings", 2)
t = doc.add_table(rows=1, cols=4); t.style = "Light Grid Accent 1"
for c, h in zip(t.rows[0].cells, ["Series", "ADF p-value", "KPSS p-value", "Conclusion"]):
    c.text = h
for row in [
    ("Level (constant)", "0.795", "< 0.01", "Not stationary"),
    ("Level (constant + trend)", "0.402", "< 0.01", "Not stationary"),
    ("Log level (constant + trend)", "0.525", "< 0.01", "Not stationary"),
    ("First difference", "< 0.001", "> 0.10", "Stationary"),
    ("First difference of log", "< 0.001", "> 0.10", "Stationary"),
    ("Seasonal difference (lag 12)", "< 0.001", "> 0.10", "Stationary"),
]:
    cells = t.add_row().cells
    for c, v in zip(cells, row):
        c.text = v
doc.add_paragraph()
bullets(doc, [
    "The level is not stationary. ADF cannot reject a unit root (p = 0.79, or 0.40 when a trend is allowed) and KPSS rejects stationarity (p < 0.01). Removing a straight-line trend is not enough: the series is difference-stationary, not trend-stationary.",
    "Taking logs does not change the conclusion. Because the variance is fairly stable (Figure 3), a log transform is optional.",
    "One difference is enough. The first difference passes both tests (ADF p < 0.001, KPSS p > 0.10). Its rolling mean is flat and its ACF and PACF have almost no significant lags, so monthly changes behave close to white noise. This points to d = 1 in ARIMA modelling.",
    "The level's ACF decays very slowly and its PACF has a single spike near 1 at lag 1, the classic pattern of a random walk with drift.",
    "Allowing for a structural break does not rescue the level. Zivot-Andrews still cannot reject a unit root (p = 0.77, best break at September 2000). On the first difference it estimates the break at October 2021, which matches the anomaly seen in Step 2.",
    "Volatility is not constant. The rolling standard deviation of the first difference spikes around 2000-2001 and 2021-2022. Later models may need a dummy variable for the 2021 break, robust methods, or to be estimated on data after the break.",
    "Seasonality is weak. Monthly changes average about 0.39 points in January against about 0.05 to 0.23 in other months, reflecting start-of-year price resets, but there are no strong seasonal spikes at lags 12, 24 or 36.",
])

# ---- Step 4 ----
doc.add_heading("Step 4: Decomposition (STL, Classical, ETS)", 1)
doc.add_paragraph(
    "Decomposition splits the series into a trend (long-run movement), a seasonal component "
    "(the pattern that repeats every 12 months) and a remainder (what is left). All three methods "
    "use additive components because the seasonal swings are small and do not grow with the level.")
doc.add_heading("Code (step04_decomposition.py)", 2)
code_block(doc, open("step04_decomposition.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run_script("step04_decomposition.py"))
figure(doc, "figures/fig04a_stl.png", "Figure 5. STL decomposition (robust, period 12).")
figure(doc, "figures/fig04b_classical.png", "Figure 6. Classical additive decomposition using a centred 2x12 moving average.")
figure(doc, "figures/fig04c_ets.png", "Figure 7. ETS(A,Ad,A) decomposition: fitted level, seasonal state and one-step-ahead errors.")
figure(doc, "figures/fig04d_seasonal_compare.png", "Figure 8. Seasonal component from each method, 2015-2026.")

doc.add_heading("Decomposition Findings", 2)
bullets(doc, [
    "The trend dominates. Trend strength is about 0.997 to 0.998 for all three methods, while seasonal strength is only about 0.03. Seasonality is real but very small: its effect is a few tenths of an index point on a series near 150.",
    "The seasonal pattern agrees across methods. Prices sit above trend from January to May (peaking in February at about +0.16 in the classical and ETS estimates) and below trend from September to December (about -0.18 in October). This is consistent with annual price increases taking effect at the start of the year.",
    "Classical and ETS seasonal components are almost identical. The ETS seasonal smoothing parameter is effectively zero, so the model chose a fixed seasonal pattern, which is exactly what classical decomposition assumes.",
    "STL lets the seasonal pattern change over time. With a 13-year seasonal window it picks up a somewhat larger and more irregular pattern after 2022. Some of that is likely noise; a longer seasonal window (for example seasonal=35) would give a steadier pattern.",
    "The remainders highlight the same events as Step 2: 2000-2001, late 2014, early 2020 and especially October 2021 (about -6.8 points in the robust STL remainder). Because robust STL down-weights outliers, these show up in its remainder instead of bending the trend, which is why its remainder standard deviation (0.75) is larger than the others (about 0.58).",
    "ETS fitted a level smoothing parameter of about 0.99, so its level follows the data almost exactly. This agrees with the unit-root finding in Step 3: the best guess for next month is close to this month's value plus a small drift. Some ETS standard errors are reported as NaN because parameters at the edge of their range (seasonal smoothing near 0) make the numerical Hessian unreliable; the point estimates are still usable.",
])

doc.add_heading("Decomposition Methods: Description and Use Cases", 2)
methods = [
    ("STL (Seasonal-Trend decomposition using LOESS)",
     "STL repeatedly applies LOESS (locally weighted regression) smoothing to separate the seasonal and trend components. The seasonal component may change slowly over time, the user controls how smooth the trend and seasonal parts are, and a robust option reduces the influence of outliers. It handles any seasonal period, but only additive decomposition directly (take logs first for multiplicative patterns). It does not produce forecasts by itself.",
     ["Exploratory analysis of series whose seasonal pattern may evolve over time.",
      "Data with outliers or structural breaks, such as the October 2021 drop here, where robust fitting keeps one-off events out of the trend.",
      "Seasonal adjustment before modelling: forecast the seasonally adjusted series with ARIMA or ETS and add the seasonal part back (the STL-forecast approach in statsmodels).",
      "Anomaly detection, by flagging large values in the remainder."]),
    ("Classical decomposition (moving average)",
     "The trend is estimated with a centred moving average (a 2x12 moving average for monthly data). The series is detrended, and the seasonal component is the average detrended value for each calendar month, so the same pattern repeats every year. The remainder is what is left. It can be additive or multiplicative. It is simple and transparent, but it loses the first and last six months of trend and remainder, assumes a fixed seasonal pattern, smooths over sudden changes and is sensitive to outliers.",
     ["Teaching, and a quick first look at trend and seasonality.",
      "Long, stable series where the seasonal pattern genuinely stays the same.",
      "A baseline to compare against more flexible methods (here it matches ETS closely, which supports a fixed seasonal pattern).",
      "Not recommended for production seasonal adjustment or for data with breaks; STL or X-13ARIMA-SEATS are better choices."]),
    ("ETS (Error, Trend, Seasonal) state space model",
     "ETS is a family of exponential smoothing models written as statistical state space models. Each component (error, trend and seasonality) is none, additive or multiplicative, and the trend can be damped. The model updates a level, slope and seasonal state every month using smoothing parameters estimated by maximum likelihood, so the decomposition comes from a fitted forecasting model. Because it is a full statistical model, it gives forecasts with prediction intervals, information criteria (AIC, BIC) for comparing model forms, and residual diagnostics. The ETS(A,Ad,A) model used here has additive error, an additive damped trend and additive seasonality.",
     ["Forecasting, especially short- to medium-term forecasts with prediction intervals.",
      "Automatically choosing between additive, multiplicative and damped forms by AIC.",
      "Producing a decomposition that is consistent with the forecasting model, so the components used for interpretation are the ones that drive the forecast.",
      "Large-scale forecasting of many series (for example, PPI series for many industries) because it is fast and needs little tuning."]),
]
for title, desc, uses in methods:
    doc.add_heading(title, 3)
    p = doc.add_paragraph(); p.add_run("Description. ").bold = True; p.add_run(desc)
    p = doc.add_paragraph(); p.add_run("Use cases:").bold = True
    bullets(doc, uses)

doc.add_heading("Which to use for this series", 3)
doc.add_paragraph(
    "For understanding this PPI series, robust STL is the most useful decomposition because it keeps the "
    "2021 break and other one-off jumps out of the trend. For forecasting, ETS is the natural next step, "
    "possibly compared with an ARIMA model with one difference (d = 1), as Step 3 suggests. Classical "
    "decomposition serves as a check: its close agreement with ETS confirms that the seasonal pattern is "
    "small and roughly fixed.")

def run(script):
    """Run a step script and return its printed output."""
    return subprocess.run([sys.executable, script], capture_output=True, text=True,
                          env={"MPLBACKEND": "Agg", "PATH": ""}, check=True).stdout

def figure(path, caption):
    doc.add_picture(path, width=Inches(6.5))
    c = doc.add_paragraph(caption); c.runs[0].italic = True

def bullets(items):
    for t in items:
        doc.add_paragraph(t, style="List Bullet")

def table(header, rows):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    doc.add_paragraph()

# ---- Step 3 ----
doc.add_heading("Step 3: Stationarity and Autocorrelation", 1)
doc.add_paragraph(
    "A series is stationary when its mean, variance and autocorrelation do not change over time. "
    "Most forecasting models (ARIMA in particular) assume stationarity, so we test the level of the "
    "series and two transformations of it: the first difference (month-to-month change) and the "
    "seasonal difference (change from the same month a year earlier).")
doc.add_heading("Tests used", 2)
table(["Test", "Null hypothesis", "How to read it"], [
    ["Augmented Dickey-Fuller (ADF)", "Unit root: the series is NOT stationary", "p < 0.05 supports stationarity"],
    ["KPSS", "The series IS stationary", "p < 0.05 indicates non-stationarity"],
    ["Ljung-Box", "No autocorrelation up to lag k", "p < 0.05 indicates autocorrelation"],
    ["ACF / PACF plots", "(visual)", "Bars outside the shaded band are significant at 5%"],
])
doc.add_paragraph(
    "ADF and KPSS have opposite null hypotheses, so they are used together: a series is called "
    "stationary only when ADF rejects and KPSS does not.")
doc.add_heading("Code (step03_stationarity_autocorrelation.py)", 2)
code_block(doc, open("step03_stationarity_autocorrelation.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run("step03_stationarity_autocorrelation.py"))
doc.add_heading("Figures", 2)
figure("figures/fig03_level_vs_difference.png",
       "Figure 3. Level of the series (top) and its first difference (bottom).")
figure("figures/fig04_acf_pacf.png",
       "Figure 4. ACF and PACF of the level (top) and of the first difference (bottom), 48 lags.")
figure("figures/fig05_change_by_month.png",
       "Figure 5. Average month-to-month change by calendar month.")
doc.add_heading("Summary of Results", 2)
table(["Series", "ADF p-value", "KPSS p-value", "Ljung-Box p (lag 12)", "Conclusion"], [
    ["Level", "0.402", "< 0.01", "< 0.001", "Non-stationary; strongly autocorrelated"],
    ["First difference", "< 0.001", "> 0.10", "0.718", "Stationary; no significant autocorrelation"],
    ["Seasonal difference (12)", "< 0.001", "> 0.10", "not tested", "Stationary"],
])
doc.add_heading("Findings", 2)
bullets([
    "The level is non-stationary. ADF cannot reject a unit root even when a linear trend is allowed (p = 0.40), "
    "and KPSS rejects stationarity (p < 0.01). The ACF of the level starts near 1 and decays very slowly, "
    "and the PACF has a single spike at lag 1: the classic signature of a random walk.",
    "One difference is enough. The first difference passes both tests (ADF p < 0.001, KPSS p > 0.10), so "
    "the series is integrated of order 1, I(1). In ARIMA terms, d = 1.",
    "The month-to-month changes behave almost like white noise. Ljung-Box does not reject 'no "
    "autocorrelation' at lags 6, 12 or 24 (p = 0.23, 0.72, 0.34). Only a few ACF/PACF bars (lags 2, 22 "
    "and 23) touch the 5% band, which is about what chance alone would produce over 48 lags. Together "
    "with the positive average change, this points to a random walk with drift: a reasonable starting "
    "benchmark is ARIMA(0,1,0) with a constant, with small AR/MA terms worth testing.",
    "Seasonality is weak. No spike appears at lag 12 or 24 in the ACF of the differences. January has the "
    "largest average change (+0.39 points, consistent with annual repricing) and June the smallest "
    "(+0.05), but the month-to-month spread is large compared with these differences.",
    "The differenced series has a few large outliers (October 2000, January 2020, October 2021 to "
    "February 2022), so its variance is not perfectly constant. These outliers should be handled "
    "(robust methods or intervention dummies) in later modelling.",
])

# ---- Step 4 ----
doc.add_heading("Step 4: Decomposition (STL, Classical, ETS)", 1)
doc.add_paragraph(
    "Decomposition splits the series into a trend-cycle component, a seasonal component and a "
    "remainder. All three methods use the additive form, Y = Trend + Seasonal + Remainder, because the "
    "size of the fluctuations does not grow with the level of the series.")
doc.add_heading("Code (step04_decomposition.py)", 2)
code_block(doc, open("step04_decomposition.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run("step04_decomposition.py"))
doc.add_paragraph(
    "Note: statsmodels reports 'nan' standard errors for several ETS parameters. This is common when a "
    "parameter sits at the edge of its allowed range (here the seasonal smoothing parameter is close to 0) "
    "and does not affect the fitted components.")
doc.add_heading("Figures", 2)
figure("figures/fig06_stl.png", "Figure 6. STL decomposition (robust, period 12, seasonal window 13).")
figure("figures/fig07_classical.png", "Figure 7. Classical additive decomposition using a 2x12 moving average.")
figure("figures/fig08_ets.png", "Figure 8. ETS(A,Ad,A) decomposition: level, seasonal state and one-step errors.")
figure("figures/fig09_ets_slope.png", "Figure 9. ETS slope state: the estimated underlying monthly change.")
doc.add_heading("Findings", 2)
bullets([
    "Trend dominates. All three methods give a trend strength of about 0.997 to 0.998 on a 0 to 1 scale.",
    "Seasonality is very weak. Seasonal strength is only about 0.03 for every method. The seasonal "
    "component moves by less than 0.35 index points a year in the classical and ETS decompositions, "
    "against a series that ranges from 100 to 155. It is positive from January to May and negative from "
    "August to December, consistent with price increases being concentrated early in the year.",
    "STL shows a seasonal pattern that changes over time, which it allows and the other two methods do "
    "not. Its robust weighting pushes the big jumps (2000-2001, 2020, 2021-2022) into the remainder "
    "rather than the trend, which makes those episodes easy to see as outliers.",
    "The classical decomposition gives a smooth trend but loses the first and last six months, and "
    "forces the same seasonal pattern on every year.",
    "In ETS, the level smoothing parameter is about 0.99, so the level follows the data almost month by "
    "month, and the seasonal smoothing parameter is close to 0, so the seasonal pattern is fixed. This "
    "matches Step 3: the series behaves like a random walk with drift plus a small, stable seasonal "
    "pattern. The ETS slope state (Figure 9) shows the underlying growth rate slowing in 2008-2010, "
    "turning negative in 2020 and rising sharply in late 2021.",
    "Practical implication: a seasonal term adds little. Non-seasonal models (random walk with drift, "
    "ARIMA(p,1,q), Holt's damped trend) are likely to forecast as well as seasonal ones. This should be "
    "checked by comparing models on a hold-out period.",
])

# ---- Method descriptions ----
doc.add_heading("Decomposition Methods: Description and Use Cases", 1)
doc.add_heading("STL (Seasonal-Trend decomposition using LOESS)", 2)
doc.add_paragraph(
    "Description: STL repeatedly applies LOESS (locally weighted regression) smoothers to separate the "
    "seasonal component from the trend. The user controls how quickly each component can change through "
    "the seasonal and trend window lengths. A robust option down-weights outliers so they stay in the "
    "remainder. STL handles any seasonal period and gives values for every observation, including the "
    "ends of the series. It only provides additive decomposition (apply it to logs for multiplicative "
    "patterns) and is a descriptive tool, not a forecasting model on its own.")
doc.add_paragraph("Use cases:")
bullets([
    "Exploratory analysis when the seasonal pattern may change over time.",
    "Series with outliers or level shifts, using robust=True.",
    "Seasonal adjustment before modelling the adjusted series (for example STL + ARIMA via statsmodels' STLForecast).",
    "Anomaly detection: large values in the robust remainder flag unusual months.",
])
doc.add_heading("Classical Moving-Average Decomposition", 2)
doc.add_paragraph(
    "Description: the trend is estimated with a centred moving average whose length equals the seasonal "
    "period (a 2x12 moving average for monthly data). The series is detrended, and the seasonal "
    "component is the average detrended value for each calendar month, adjusted to sum to zero. The "
    "remainder is what is left. It can be additive or multiplicative. It is simple and transparent, but it "
    "assumes the seasonal pattern is identical every year, loses half a period of trend at each end, "
    "over-smooths sudden changes, and is sensitive to outliers.")
doc.add_paragraph("Use cases:")
bullets([
    "Teaching and quick first looks, because every step can be checked by hand.",
    "Series with a stable, regular seasonal pattern and few outliers.",
    "A baseline to compare against more flexible methods such as STL or X-13ARIMA-SEATS.",
    "Producing simple seasonal indices (for example, 'January is typically 0.12 points above trend').",
])
doc.add_heading("ETS (Error, Trend, Seasonal exponential smoothing)", 2)
doc.add_paragraph(
    "Description: ETS is a family of state-space models. Each month, hidden states for the level, the "
    "trend (slope) and the seasonal pattern are updated using smoothing parameters (alpha, beta, gamma) "
    "estimated by maximum likelihood. Each component can be none, additive or multiplicative, and the "
    "trend can be damped. The decomposition comes from the fitted states. Unlike STL and classical "
    "decomposition, ETS is a full statistical model: it produces forecasts with prediction intervals, "
    "and candidate models can be compared with AIC. Its states adapt over time, but they are "
    "estimated using past data only, so they react to changes with a lag.")
doc.add_paragraph("Use cases:")
bullets([
    "Forecasting, especially short- to medium-term business and economic series.",
    "Choosing between trend and seasonal structures (additive, multiplicative, damped) using AIC.",
    "Tracking how the underlying level and growth rate evolve in real time (the slope state).",
    "Automated forecasting of many series, since model selection can be done by information criteria.",
])

doc.save("PPI_Advertising_TimeSeries.docx")
print("saved")
