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

doc.save("PPI_Advertising_TimeSeries.docx")
print("saved")
