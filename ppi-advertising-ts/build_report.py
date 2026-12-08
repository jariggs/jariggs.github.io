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
    "2021 to 2022 break: an unusual low reading in October 2021 (134.95) is followed by a sharp rise to about 149 by mid-2022. The extra decimal places from July 2021 onward reflect a BLS-wide change in published precision (all PPI indexes moved from one to three decimal places, starting with July 2021 data), not a change in calculation; see Step 8. The October 2021 to February 2022 movement is a possible structural break that should be considered in later modelling.",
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

# ---- Step 5 ----
doc.add_heading("Step 5: Comparing the Three Decompositions", 1)
doc.add_paragraph(
    "A decomposition describes a series but does not forecast it on its own. To compare the three on "
    "forecast accuracy and information criteria, each was turned into a forecasting model:")
bullets([
    "STL + drift: remove the STL seasonal component, forecast the seasonally adjusted series with a "
    "random walk with drift (ARIMA(0,1,0) with a constant), then add back the last year's seasonal values.",
    "Classical + drift: the same, using the fixed classical seasonal indices.",
    "ETS(A,Ad,A): forecasts from its own state-space model.",
    "Benchmark: a random walk with drift on the raw series, with no seasonal component. It shows whether "
    "modelling seasonality helps at all.",
])
doc.add_paragraph(
    "STL and classical use the same forecasting model for the adjusted series, so any difference between "
    "them comes from the decomposition. Error measures: MAE (also called MAD), MSE (also called MSD), "
    "RMSE (the square root of MSE, in index points) and MAPE (mean absolute percentage error).")
doc.add_heading("Code (step05_compare_decompositions.py)", 2)
code_block(doc, open("step05_compare_decompositions.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run("step05_compare_decompositions.py"))
doc.add_heading("Figures", 2)
figure("figures/fig10_residuals.png",
       "Figure 10. One-step-ahead residuals of each model (left) and their autocorrelation (right).")
figure("figures/fig11_residual_histograms.png",
       "Figure 11. Distribution of one-step residuals with a fitted normal curve (red).")
figure("figures/fig12_holdout_forecasts.png",
       "Figure 12. 24-month hold-out forecasts (Nov 2024 to Oct 2026) against actual values.")

doc.add_heading("Summary Tables", 2)
doc.add_paragraph("Residual behaviour (one-step forecast residuals, full sample):")
table(["Model", "Std", "Ljung-Box p (12)", "Ljung-Box p (24)", "Excess kurtosis", "Jarque-Bera p"], [
    ["STL + drift", "0.571", "0.345", "0.101", "38.7", "< 0.001"],
    ["Classical + drift", "0.578", "0.597", "0.194", "35.2", "< 0.001"],
    ["ETS(A,Ad,A)", "0.580", "0.606", "0.154", "37.2", "< 0.001"],
    ["Benchmark: RW + drift", "0.585", "0.717", "0.339", "35.0", "< 0.001"],
])
doc.add_paragraph("Fixed 24-month hold-out (train to Oct 2024, test Nov 2024 to Oct 2026):")
table(["Model", "MAE (MAD)", "MSE (MSD)", "RMSE", "MAPE %"], [
    ["STL + drift", "1.706", "3.276", "1.810", "1.113"],
    ["Classical + drift", "1.648", "2.967", "1.722", "1.075"],
    ["ETS(A,Ad,A)", "1.399", "2.185", "1.478", "0.914"],
    ["Benchmark: RW + drift", "1.423", "2.253", "1.501", "0.929"],
])
doc.add_paragraph("Rolling-origin RMSE by forecast horizon (origins Dec 2021 to Sep 2026):")
table(["Model", "h = 1", "h = 3", "h = 6", "h = 12"], [
    ["STL + drift", "0.751", "1.386", "1.737", "1.442"],
    ["Classical + drift", "0.603", "1.199", "1.418", "1.437"],
    ["ETS(A,Ad,A)", "0.753", "1.450", "1.840", "2.293"],
    ["Benchmark: RW + drift", "0.607", "1.207", "1.405", "1.438"],
])
doc.add_paragraph("Rolling-origin RMSE, forecast origins Jan 2023 onward (after the 2021-2022 surge):")
table(["Model", "h = 1", "h = 3", "h = 6", "h = 12"], [
    ["STL + drift", "0.581", "0.798", "1.210", "0.874"],
    ["Classical + drift", "0.390", "0.570", "0.809", "0.869"],
    ["ETS(A,Ad,A)", "0.397", "0.606", "0.916", "1.017"],
    ["Benchmark: RW + drift", "0.377", "0.515", "0.747", "0.870"],
])
doc.add_paragraph("Information criteria on a common basis (original scale, same 375 months; lower is better):")
table(["Model", "Parameters k", "AIC", "BIC"], [
    ["STL + drift", "13 (lower bound)", "-394.1", "-343.1"],
    ["Classical + drift", "13", "-385.7", "-334.6"],
    ["ETS(A,Ad,A)", "18", "-369.4", "-298.8"],
    ["Benchmark: RW + drift", "2", "-398.3", "-390.4"],
])
doc.add_paragraph(
    "Note on AIC/BIC: the values statsmodels reports for each model (table C1 in the output) cannot be "
    "compared directly, because the STL and classical drift models are fitted to seasonally adjusted data "
    "and do not count the seasonal parameters. The common-basis values use the same residual scale, the "
    "same sample and an explicit parameter count for every model. STL's count of 13 is a lower bound "
    "because its seasonal pattern changes over time, which uses more effective parameters.")

doc.add_heading("Findings", 2)
doc.add_paragraph("Residual behaviour")
bullets([
    "Decomposition remainders: STL and classical remainders are strongly autocorrelated (lag-1 "
    "autocorrelation 0.73 and 0.57; Ljung-Box p < 0.001). This is expected: their smoothers spread each "
    "price jump over several months, leaving runs of same-signed remainders. The ETS remainder is the "
    "one-step forecast error and is uncorrelated (Ljung-Box p = 0.61 at lag 12).",
    "One-step forecast residuals: all four models leave white-noise residuals (Ljung-Box p > 0.10 at "
    "lags 12 and 24) with almost the same standard deviation (0.57 to 0.59 points). None is clearly "
    "better here.",
    "All residuals are far from normal: excess kurtosis of 35 to 39 and Jarque-Bera p < 0.001, driven by a "
    "few large jumps (Oct 2000, Jan 2020, Oct 2021 to Feb 2022). Prediction intervals that assume "
    "normal errors will be too wide in calm months and too narrow around shocks.",
    "ETS residuals have a small positive mean (0.05), meaning it slightly under-predicts on average; the "
    "drift models have zero-mean residuals by construction.",
])
doc.add_paragraph("Out-of-sample forecast errors")
bullets([
    "Fixed 24-month hold-out: ETS has the lowest errors (MAE 1.40, RMSE 1.48, MAPE 0.91%), almost tied "
    "with the benchmark (MAE 1.42). Classical (MAE 1.65) and STL (MAE 1.71) are worse. All models "
    "over-forecast (Figure 12) because price growth slowed after late 2024; ETS's damped trend "
    "flattens its forecast and over-forecasts least.",
    "Rolling origin, Dec 2021 onward: classical and the benchmark are best and effectively tied at every "
    "horizon. STL is worse at 1 to 6 months. ETS is worst at 12 months (RMSE 2.29 against 1.44) because "
    "its slope state chased the 2022 surge and projected it forward.",
    "Rolling origin, Jan 2023 onward: the benchmark is best or tied at every horizon, classical is a close "
    "second, ETS third and STL last at short horizons. STL's end-of-sample seasonal estimates are noisy, "
    "which hurts 1- to 6-month forecasts, but this error cancels out at a 12-month horizon.",
    "Percentage errors are small for every model (MAPE under 1.2%), so the differences are real but modest.",
])
doc.add_paragraph("Information criteria")
bullets([
    "On the common basis, the benchmark has the lowest AIC (-398.3) and by far the lowest BIC (-390.4). "
    "Adding a seasonal component does not improve fit enough to justify the extra parameters.",
    "Among the decompositions, STL has the lowest AIC (-394.1) but its parameter count is understated; "
    "classical is next (-385.7); ETS is last (-369.4, BIC -298.8) because its 18 parameters are heavily "
    "penalised and its fit is no better.",
])
doc.add_paragraph("Overall")
bullets([
    "No decomposition consistently beats the non-seasonal random walk with drift. This confirms Steps 3 "
    "and 4: seasonality in this series is negligible, and a seasonal component mostly adds noise.",
    "Among the three, classical decomposition is the most reliable: it is as accurate as the benchmark in "
    "rolling-origin tests, has clean residuals, and its fixed seasonal indices are easy to interpret.",
    "ETS did best on the single 24-month hold-out thanks to its damped trend, but it reacts too strongly "
    "to sudden jumps and has the worst information criteria.",
    "STL is the best tool for describing the series and flagging outliers (robust remainder), but the "
    "weakest of the three for short-term forecasting.",
    "Next steps: model the series without a seasonal component (random walk with drift, ARIMA(p,1,q), "
    "damped Holt), add intervention terms or robust estimation for the 2000, 2020 and 2021-2022 shocks, "
    "and use bootstrapped or non-normal prediction intervals because of the heavy-tailed residuals.",
])

# ---- Step 6 ----
doc.add_heading("Step 6: Forecasting Models: Random Walk with Drift, ARIMA(p,1,q), Damped Trend", 1)
doc.add_paragraph(
    "Step 5 showed that seasonality adds nothing, so three non-seasonal models are fitted to the raw series:")
bullets([
    "Random walk with drift, ARIMA(0,1,0) with a constant: next month = this month + average monthly change. "
    "Suggested by Step 3, where the differenced series looked like white noise.",
    "ARIMA(p,1,q) with drift: adds autoregressive (p) and moving-average (q) terms to the differenced series. "
    "The order was chosen by AIC over p, q = 0 to 3 using only the training data (to October 2024), so the "
    "hold-out period did not influence the choice. The winner was ARIMA(0,1,2).",
    "Damped trend, Holt's method ETS(A,Ad,N): exponential smoothing of the level and slope, with the slope "
    "shrinking toward zero over the forecast horizon so forecasts flatten out.",
])
doc.add_paragraph(
    "Evaluation covers residual diagnostics, information criteria, a fixed 24-month hold-out, rolling-origin "
    "forecasts at 1, 3, 6 and 12 months, Diebold-Mariano tests of whether accuracy differences are "
    "statistically significant, and how often the prediction intervals actually contain the outcome.")
doc.add_heading("Code (step06_forecast_models.py)", 2)
code_block(doc, open("step06_forecast_models.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run("step06_forecast_models.py"))
doc.add_heading("Figures", 2)
figure("figures/fig13_model_residuals.png",
       "Figure 13. One-step residuals (left) and their autocorrelation (right) for each model.")
figure("figures/fig14_model_holdout.png",
       "Figure 14. 24-month hold-out forecasts with 95% prediction intervals. The RW + drift line lies almost "
       "exactly under the ARIMA(0,1,2) line.")
figure("figures/fig15_rmse_by_horizon.png",
       "Figure 15. Rolling-origin RMSE by forecast horizon for the full window (left) and after the "
       "2021-2022 surge (right).")
figure("figures/fig16_final_forecast.png",
       "Figure 16. 12-month forecast (Nov 2026 to Oct 2027) from the recommended random walk with drift, "
       "with 80% and 95% intervals; the other two models are shown as dashed lines.")

doc.add_heading("Summary Tables", 2)
doc.add_paragraph("Fitted models (full sample):")
table(["Model", "Key estimates", "Ljung-Box p (12)", "Residual std"], [
    ["RW + drift", "drift = 0.146 points/month", "0.703", "0.586"],
    ["ARIMA(0,1,2) + drift", "drift = 0.146; MA1 = -0.006; MA2 = 0.116", "0.985", "0.582"],
    ["Damped trend", "alpha = 0.986; beta = 0.032; phi = 0.980", "0.715", "0.589"],
])
doc.add_paragraph("Information criteria, common basis (lower is better):")
table(["Model", "k", "AIC", "AICc", "BIC"], [
    ["RW + drift", "2", "-398.3", "-398.2", "-390.4"],
    ["ARIMA(0,1,2) + drift", "4", "-399.1", "-399.0", "-383.4"],
    ["Damped trend", "6", "-383.9", "-383.7", "-360.3"],
])
doc.add_paragraph("Fixed 24-month hold-out (train to Oct 2024, test Nov 2024 to Oct 2026):")
table(["Model", "MAE (MAD)", "MSE (MSD)", "RMSE", "MAPE %"], [
    ["RW + drift", "1.423", "2.253", "1.501", "0.929"],
    ["ARIMA(0,1,2) + drift", "1.460", "2.369", "1.539", "0.953"],
    ["Damped trend", "1.078", "1.350", "1.162", "0.704"],
    ["Combination (RW + damped)", "1.251", "1.755", "1.325", "0.817"],
])
doc.add_paragraph("Rolling-origin RMSE, origins Nov 2021 onward (MAE, MSE and MAPE are in the output):")
table(["Model", "h = 1", "h = 3", "h = 6", "h = 12"], [
    ["RW + drift", "0.607", "1.207", "1.405", "1.438"],
    ["ARIMA(0,1,2) + drift", "0.772", "1.388", "1.589", "1.632"],
    ["Damped trend", "0.753", "1.458", "1.827", "2.267"],
    ["Combination (RW + damped)", "0.673", "1.319", "1.580", "1.756"],
])
doc.add_paragraph("Rolling-origin RMSE, origins Jan 2023 onward:")
table(["Model", "h = 1", "h = 3", "h = 6", "h = 12"], [
    ["RW + drift", "0.377", "0.515", "0.747", "0.870"],
    ["ARIMA(0,1,2) + drift", "0.382", "0.528", "0.764", "0.883"],
    ["Damped trend", "0.382", "0.552", "0.855", "1.017"],
    ["Combination (RW + damped)", "0.379", "0.529", "0.788", "0.900"],
])
doc.add_paragraph("Prediction-interval coverage, rolling origin Nov 2021 onward (targets 80% and 95%):")
table(["Model", "80% at h=1", "95% at h=1", "80% at h=12", "95% at h=12"], [
    ["RW + drift", "88.1", "94.9", "95.8", "95.8"],
    ["ARIMA(0,1,2) + drift", "89.8", "94.9", "95.8", "95.8"],
    ["Damped trend", "88.1", "94.9", "91.7", "95.8"],
])

doc.add_heading("Findings", 2)
doc.add_paragraph("Model fit")
bullets([
    "All three models leave white-noise residuals (Ljung-Box p > 0.25), so each captures the autocorrelation "
    "in the data. Residuals remain very heavy-tailed for all three because of the 2000, 2020 and 2021-2022 shocks.",
    "ARIMA(0,1,2) adds almost nothing to the random walk: the MA1 coefficient is essentially zero and MA2 is "
    "small (0.116). On the training data its AIC was only 1.5 points better than ARIMA(0,1,0), within the "
    "range usually treated as no real difference.",
    "The damped-trend model's level smoothing parameter (0.986) is close to 1, so it also behaves much like a "
    "random walk, but with a slope that adapts to recent growth and then fades out (phi = 0.98).",
    "Information criteria: ARIMA(0,1,2) has a marginally lower AIC (-399.1 against -398.3), but BIC, which "
    "penalises extra parameters more, clearly prefers the random walk with drift (-390.4 against -383.4). "
    "The damped trend is last on all criteria.",
])
doc.add_paragraph("Forecast accuracy")
bullets([
    "Fixed hold-out: the damped trend wins clearly (RMSE 1.16 against 1.50 for the random walk). Price growth "
    "slowed after October 2024, and the damped trend's flattening forecast happened to match that.",
    "Rolling origin: across 34 to 59 forecast origins, the random walk with drift has the lowest RMSE "
    "at every horizon in both windows, and the lowest MAE and MAPE everywhere except 1 month ahead after "
    "2023, where the damped trend is marginally lower (MAE 0.299 against 0.303). ARIMA(0,1,2) is a close second; the damped trend is worst, "
    "especially at 12 months in the full window (RMSE 2.27 against 1.44) because its slope chased the 2022 "
    "surge.",
    "The rolling-origin results are the more reliable guide: they average over many starting points, whereas "
    "the fixed hold-out is a single 24-month path that rewards whichever model's trend happened to match.",
    "Diebold-Mariano tests find no statistically significant difference in accuracy between the random walk "
    "and either alternative, except that ARIMA(0,1,2) is significantly worse at 6 months after 2023 (p = 0.045). "
    "The other models never significantly beat the random walk.",
    "An equal-weight average of the random walk and the damped trend falls between the two: it improves on the "
    "random walk in the fixed hold-out but not in the rolling tests.",
])
doc.add_paragraph("Prediction intervals")
bullets([
    "The 95% intervals contain the outcome about 95% of the time over the full window, which looks right, but "
    "for the wrong reason: they are too wide in calm periods (100% coverage after January 2023) and only "
    "cover the shock months because the shocks inflate the estimated variance.",
    "The 80% intervals are too wide (88% to 96% coverage instead of 80%). Narrower, more realistic intervals "
    "would come from bootstrapping residuals or estimating the variance on recent, calmer data.",
])
doc.add_paragraph("Recommendation for prediction")
bullets([
    "Primary model: random walk with drift. It is the simplest model, has the best BIC, is the most accurate "
    "in the rolling-origin tests (lowest RMSE at every horizon), and no alternative beats it significantly. Its 12-month "
    "forecast is 156.5 in October 2027 (95% interval 152.6 to 160.5), about 1.1% above October 2026.",
    "ARIMA(0,1,2) is not worth its extra complexity: its forecasts are almost identical to the random walk "
    "and slightly less accurate.",
    "Damped trend as a scenario check: use it when there is reason to expect growth to slow, as happened in "
    "2025-2026. Its 12-month forecast is lower (155.7 in October 2027) and gives a useful lower-growth "
    "scenario alongside the random walk.",
    "Caveat: the drift (0.146 points per month) is a full-sample average that includes the 2021-2022 surge. "
    "If that surge was a one-off methodology change, the drift may overstate future growth. Estimating the "
    "drift on post-2022 data only, or adding an intervention term for the surge, would be a sensible "
    "refinement, along with bootstrapped prediction intervals.",
])

# ---- Step 7 ----
doc.add_heading("Step 7: Accounting for the 2021-2022 Surge", 1)
doc.add_paragraph(
    "Between October 2021 and February 2022 the index dipped by 3.4 points and then rose by about 13 points in "
    "four months, far outside its normal month-to-month behaviour. (The move to three decimal places from July "
    "2021 is a BLS-wide change in published precision, not a change in calculation; Step 8 sets out what "
    "coincided with the surge.) Whatever its cause, the surge behaves like a one-off shift rather than ordinary "
    "price growth. Step 6 found that the random walk with "
    "drift is the best model, but its drift (0.146 points per month) is a full-sample average that includes "
    "the surge. This step tests two remedies.")
doc.add_paragraph("Remedy 1: a better drift estimate. Three versions of the random walk with drift are compared:")
bullets([
    "D1 Full-sample drift (baseline from Step 6).",
    "D2 Post-2022 drift: the average monthly change from January 2023 onward only (46 months).",
    "D3 Drift + surge terms: the full 31-year history with two intervention terms. A 'surge ramp' lets the "
    "level rise linearly from November 2021 to February 2022, and its coefficient is the total permanent "
    "shift. An 'October 2021 dip' term handles the one-month fall and recovery. The drift is then estimated "
    "from the normal months.",
])
doc.add_paragraph("Remedy 2: better prediction intervals. Three interval methods are compared for each drift model:")
bullets([
    "I1 Normal theory: forecast variance h*s^2 + h^2*se(drift)^2, assuming normal errors.",
    "I2 Bootstrap (own residuals): simulate 5,000 future paths by resampling the model's own residuals. "
    "This uses the actual heavy-tailed error distribution instead of assuming normality.",
    "I3 Bootstrap (recent 36 months): the same, but resampling only the last 36 residuals, on the "
    "assumption that the near future looks like the recent, calmer period.",
])
doc.add_paragraph(
    "Both bootstraps also resample the drift estimate, so uncertainty about the drift is included. Intervals "
    "are judged on coverage (how often the actual value falls inside; the target is 80% or 95%), width, and "
    "the Winkler interval score. The Winkler score adds the interval width to a penalty for every miss, so it "
    "rewards intervals that are narrow but still reliable; lower is better. Because the post-2022 drift needs "
    "at least a year of post-2022 data, the rolling-origin evaluation uses forecast origins from January 2024 "
    "to September 2026.")
doc.add_heading("Code (step07_drift_and_bootstrap.py)", 2)
code_block(doc, open("step07_drift_and_bootstrap.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run("step07_drift_and_bootstrap.py"))
doc.add_heading("Figures", 2)
figure("figures/fig17_drift_estimates.png",
       "Figure 17. Monthly changes (grey), their 24-month rolling average (black) and the three drift estimates.")
figure("figures/fig18_interval_coverage.png",
       "Figure 18. Actual coverage of 80% (top) and 95% (bottom) intervals by horizon, for each drift model and "
       "interval method. The dashed line is the target. For D2, the two bootstrap lines coincide because the "
       "post-2022 residuals and the last 36 residuals are nearly the same set.")
figure("figures/fig19_final_forecast_intervals.png",
       "Figure 19. 12-month forecasts from the three drift models, with D3's 80% and 95% intervals under each "
       "interval method.")

doc.add_heading("Summary Tables", 2)
doc.add_paragraph("Drift estimates (full sample to Oct 2026):")
table(["Model", "Months used", "Drift (pts/month)", "Std error", "Implied annual growth", "Residual std"], [
    ["D1 Full-sample", "376", "0.146", "0.030", "1.14%", "0.585"],
    ["D2 Post-2022", "46", "0.120", "0.055", "0.93%", "0.376"],
    ["D3 Drift + surge terms", "376", "0.122", "0.022", "0.95%", "0.422"],
])
doc.add_paragraph("Rolling-origin point accuracy (origins Jan 2024 to Sep 2026). Mean error below zero means over-forecasting:")
table(["Model", "RMSE h=1", "RMSE h=6", "RMSE h=12", "MAE h=12", "MAPE h=12", "Mean error h=12"], [
    ["D1 Full-sample", "0.413", "0.690", "0.796", "0.635", "0.415%", "-0.450"],
    ["D2 Post-2022", "0.423", "0.784", "0.870", "0.663", "0.433%", "-0.041"],
    ["D3 Drift + surge terms", "0.414", "0.690", "0.673", "0.511", "0.333%", "-0.149"],
])
doc.add_paragraph("Fixed 24-month hold-out (train to Oct 2024, test Nov 2024 to Oct 2026):")
table(["Model", "Drift at Oct 2024", "MAE (MAD)", "MSE (MSD)", "RMSE", "MAPE %"], [
    ["D1 Full-sample", "0.150", "1.423", "2.253", "1.501", "0.929"],
    ["D2 Post-2022", "0.158", "1.530", "2.601", "1.613", "0.998"],
    ["D3 Drift + surge terms", "0.125", "1.110", "1.396", "1.181", "0.725"],
])
doc.add_paragraph("Interval performance, all horizons pooled (rolling origin; targets 80% and 95%; lower Winkler is better):")
table(["Drift model", "Interval method", "Coverage 80%", "Coverage 95%", "Winkler 80%", "Winkler 95%"], [
    ["D3", "I3 Bootstrap (recent 36)", "81.6", "93.0", "2.18", "3.15"],
    ["D3", "I1 Normal", "92.1", "97.4", "2.39", "3.45"],
    ["D3", "I2 Bootstrap (own)", "82.5", "99.1", "2.33", "3.55"],
    ["D2", "I2 Bootstrap (own)", "83.3", "93.9", "2.50", "3.61"],
    ["D2", "I3 Bootstrap (recent 36)", "83.3", "93.9", "2.48", "3.62"],
    ["D2", "I1 Normal", "85.1", "93.0", "2.50", "3.64"],
    ["D1", "I1 Normal", "96.5", "100.0", "3.15", "4.77"],
    ["D1", "I2 Bootstrap (own)", "83.3", "99.1", "2.67", "4.95"],
    ["D1", "I3 Bootstrap (recent 36)", "92.1", "99.1", "3.68", "6.50"],
])
doc.add_paragraph("Forecast for October 2027 (last actual: 154.77 in October 2026):")
table(["Model and intervals", "Forecast", "80% interval", "95% interval", "95% width"], [
    ["D1 + Normal (Step 6 approach)", "156.52", "153.88 - 159.16", "152.48 - 160.55", "8.07"],
    ["D2 + Normal", "156.20", "154.33 - 158.08", "153.34 - 159.07", "5.73"],
    ["D3 + Normal", "156.23", "154.33 - 158.14", "153.33 - 159.14", "5.82"],
    ["D3 + Bootstrap (recent 36)", "156.23", "154.48 - 158.00", "153.63 - 159.02", "5.39"],
])

doc.add_heading("Findings", 2)
doc.add_paragraph("Remedy 1: the drift")
bullets([
    "The surge inflated the drift. Once the surge is handled, both methods agree that the underlying growth is "
    "about 0.12 points per month (about 0.95% a year), not 0.146 (1.14%). D1 overstates growth by about 20%.",
    "The surge is a one-time level shift, not a change in the growth rate. The intervention model estimates a "
    "permanent shift of 8.85 points (95% CI 7.1 to 10.6) and an October 2021 dip of 3.6 points, both highly "
    "significant (p < 0.001). The average monthly change before October 2021 (0.122) and after 2022 (0.120) "
    "are almost identical (Welch t-test p = 0.97).",
    "D3 is the most appropriate drift. It uses the whole 31-year history, so its drift is the most precise "
    "(standard error 0.022 against 0.055 for D2), while still excluding the surge. It is also the most accurate "
    "at 12 months (RMSE 0.67 against 0.80 for D1 and 0.87 for D2) and in the fixed hold-out (RMSE 1.18 against "
    "1.50 and 1.61).",
    "D1 is biased upward: at 12 months it over-forecasts by 0.45 points on average. D3's average error is "
    "much smaller (-0.15).",
    "D2 is unbiased in principle but too noisy in practice. With only 12 to 46 months of data its drift moves "
    "around a lot; at the October 2024 cut-off it was 0.158, higher than D1, because 2024 happened to be a fast-"
    "growth year. That is why D2 does worst in the hold-out.",
    "Caution: the accuracy differences are not statistically significant (Diebold-Mariano p > 0.10 at all "
    "horizons), because the evaluation window is short (22 to 33 forecasts per horizon). The case for D3 rests "
    "on the statistical evidence above, its lack of bias and its consistent ranking, not on significance tests.",
])
doc.add_paragraph("Remedy 2: the intervals")
bullets([
    "Normal-theory intervals with the full-sample model (D1) are too wide: 96.5% of outcomes fall inside the "
    "80% interval and 100% inside the 95% interval. The surge and other shocks inflate the residual variance, "
    "so the intervals are wider than they need to be in normal times.",
    "Bootstrapping alone does not fix this. Bootstrapping D1's own residuals gives about the right 80% coverage "
    "(83%), but its 95% intervals are still too wide (99%) because the shock months remain in the resampling "
    "pool. Bootstrapping D1's last 36 residuals is the worst option of all, because until late 2024 those 36 "
    "months still contained the surge.",
    "The improvement comes from combining the two remedies. With the surge handled by intervention terms (D3), "
    "the residuals are much better behaved (standard deviation 0.42 against 0.59; excess kurtosis 14 against 35). "
    "D3 with bootstrapped intervals from the last 36 months has coverage closest to target (81.6% and 93.0%) "
    "and the best Winkler scores, about one-third better than Step 6's approach (3.15 against 4.77).",
    "Coverage is too low at 1 month ahead for every method (64% to 79% for 80% intervals with D3), but too high "
    "at 12 months. This is because individual months vary more than the random walk implies, while longer-run "
    "changes are smoother. With only 22 to 33 forecasts per horizon, coverage figures have a margin of error of "
    "roughly plus or minus 7 to 17 percentage points, so small differences should not be over-read.",
    "The bootstrap from recent residuals assumes the coming months will resemble the last three years. If a "
    "large shock occurs, these intervals will miss it. The 95% interval from D3 with own-residual bootstrap "
    "(153.57 to 159.44) is a more cautious alternative that keeps the long-run shock history.",
])
doc.add_paragraph("Recommendation")
bullets([
    "Use the random walk with drift plus surge intervention terms (D3) as the forecasting model, with "
    "bootstrapped prediction intervals from the most recent 36 residuals.",
    "Forecast for October 2027: 156.2, with an 80% interval of 154.5 to 158.0 and a 95% interval of 153.6 to "
    "159.0. This is about 0.9% above October 2026. The interval is about one-third narrower than Step 6's "
    "(5.4 points wide against 8.1), and the point forecast is 0.3 points lower.",
    "Review the model if BLS announces further methodology changes, and re-estimate it as new data arrive. "
    "The 36-month bootstrap window should be kept free of any future one-off shifts, which should be handled "
    "with intervention terms, as here.",
])

# ---- Step 8 ----
doc.add_heading("Step 8: Final Model, Forecast to October 2027 and Outlier Periods", 1)
doc.add_paragraph(
    "The final model combines both remedies from Step 7: a random walk with drift plus intervention terms "
    "for the 2021-2022 surge, with prediction intervals bootstrapped from the most recent 36 residuals. The "
    "plot shows the raw monthly values as a scatterplot, the model's one-step fitted values as a solid line, "
    "and the forecast to October 2027 as a dashed line with 80% and 95% bands. The three outlier periods are "
    "shaded, lettered and explained.")
doc.add_heading("Code (step08_final_model_plot.py)", 2)
code_block(doc, open("step08_final_model_plot.py").read())
doc.add_heading("Console Output", 2)
code_block(doc, run("step08_final_model_plot.py"))
doc.add_paragraph(
    "Note: this step uses 10,000 bootstrap paths and its own random seed, so the interval limits can differ "
    "from Step 7 in the second decimal place.")
doc.add_heading("Figure 20", 2)
figure("figures/fig20_final_model.png",
       "Figure 20. Actual values (points), the final model's fitted values (solid) and forecast to October 2027 "
       "(dashed) with bootstrapped 80% and 95% intervals. Lettered boxes explain the outlier periods. The "
       "lower panel enlarges 2019 to 2027.")
doc.add_heading("Forecast", 2)
table(["Month", "Forecast", "80% interval", "95% interval"], [
    ["Nov 2026", "154.89", "154.47 - 155.57", "154.02 - 155.74"],
    ["Jan 2027", "155.14", "154.31 - 156.05", "153.92 - 156.60"],
    ["Apr 2027", "155.50", "154.30 - 156.80", "153.72 - 157.55"],
    ["Jul 2027", "155.87", "154.37 - 157.47", "153.61 - 158.38"],
    ["Oct 2027", "156.23", "154.46 - 158.05", "153.61 - 159.04"],
])
doc.add_heading("The Outlier Periods", 2)
doc.add_paragraph(
    "BLS does not publish reasons for individual index movements, so the explanations below describe what "
    "coincided with each period. They are context, not confirmed causes.")
bullets([
    "A. October 2000 (+3.4 points, +3.1%): the peak of the 2000 advertising boom. U.S. advertising spending grew "
    "about 13% in 2000, the largest increase in 16 years, driven by heavy spending from dot-com companies, the "
    "presidential election and the Sydney Olympics (September 2000). Analysts noted that these boosts were not "
    "repeated in 2001. The index kept rising into early 2001 and then levelled off.",
    "B. January 2020 (-2.3 points, -1.6%): the BLS PPI Detailed Report for January 2020 lists advertising agency "
    "services among that month's price declines but gives no reason. January is when many agency fees and "
    "contracts are reset, and the drop came before COVID-19 reached the U.S. The index then kept falling until "
    "mid-2020 as the pandemic cut advertising budgets.",
    "C. October 2021 to February 2022 (-3.4 points, then +13.0 points): BLS reorganised the product indexes "
    "within this industry at this time. A new 'advertising agency services' index was started with September "
    "2021 = 100, and several older sub-indexes on earlier bases end in 2021. A change in the components feeding "
    "the industry index is a plausible reason for the one-month dip and rapid catch-up. The surge also coincided "
    "with a record rebound in U.S. advertising (spending up about 22% in 2021, the strongest growth in decades) "
    "and with economy-wide inflation in late 2021. The model treats the episode as a one-off level shift of "
    "8.85 points plus a one-month dip of 3.62 points, so it does not affect the forecast growth rate.",
])
doc.add_heading("Correction to Earlier Steps", 2)
doc.add_paragraph(
    "Earlier steps suggested that the move to three decimal places from July 2021 indicated a change in how this "
    "index is calculated. BLS documentation shows that this was a change in published precision for all PPI "
    "indexes, starting with July 2021 data; published percent changes stayed at one decimal place and earlier "
    "data were not revised. It is not evidence of a calculation change for this series. The modelling conclusions "
    "are unaffected: the surge terms in the final model describe the October 2021 to February 2022 shift "
    "whatever its cause.")
doc.add_heading("Sources", 2)
bullets([
    "BLS, PPI to publish index values to 3 decimal places (2021): https://www.bls.gov/ppi/notices/2021/ppi-to-publish-interim-index-values-to-3-decimal-places.htm",
    "BLS, PPI to publish interim index values to 3 decimal places (2022): https://www.bls.gov/ppi/notices/2022/ppi-to-publish-interim-index-values-to-3-decimal-places.htm",
    "BLS, PPI Detailed Report, January 2020: https://blsmon1.bls.gov/ppi/detailed-report/ppi-detailed-report-january-2020.pdf",
    "BLS, PPI Detailed Report, November 2021: https://www.bls.gov/ppi/detailed-report/ppi-detailed-report-november-2021.pdf",
    "BLS data series, Advertising agency services (Sep 2021 = 100): https://data.bls.gov/timeseries/PCU5418105418104",
    "FRED, Advertising agencies: advertising agency services: https://fred.stlouisfed.org/series/PCU5418105418104",
    "FRED, PPI advertising series listing: https://fred.stlouisfed.org/tags/series?t=advertisement%3Bindustry%3Bppi",
    "MediaPost, Ad spending up by 13.3% in 2000: https://www.mediapost.com/publications/article/10702/ad-spending-up-by-133-in-2000.html",
    "News On 6 (AP), Ad spending to climb this year (Coen, 2000): https://www.newson6.com/story/5e36853b2f69d76f6209a942/ad-spending-to-climb-this-year",
    "Chief Marketer, 2001 annual report: https://www.chiefmarketer.com/2001-annual-report-introduction-proceed-with-caution/",
    "MediaPost, U.S. advertising, marketing spend up nearly 22% in 2021: https://www.mediapost.com/publications/article/370466/us-advertising-marketing-spend-up-nearly-22-in.html",
    "Hollywood Reporter, Advertising record 2021 COVID rebound: https://www.hollywoodreporter.com/business/business-news/advertising-record-2021-covid-rebound-1234966706/",
])

doc.save("PPI_Advertising_TimeSeries.docx")
print("saved")
