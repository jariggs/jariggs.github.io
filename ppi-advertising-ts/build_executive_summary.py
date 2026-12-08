"""Builds the executive summary (PPI_Advertising_Executive_Summary.docx).
Charts come from step09_summary_charts.py; numbers come from Steps 1-9 of the full report."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BLUE = RGBColor(0x2A, 0x6F, 0x97)
# When build_report.py runs this file it passes its own document as DOC, so the summary
# becomes the first section of the full report; run on its own, it makes a standalone file.
EMBED = "DOC" in globals()
L = 1 if EMBED else 0          # heading level offset when embedded
if EMBED:
    doc = DOC
else:
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.8)
    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(4)

def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)

def table(header, rows, widths=None, bold_first=False):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for i, c in enumerate(row.cells):
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9.5)
            if widths:
                c.width = Inches(widths[i])
    doc.add_paragraph()
    return t

def bullet(text, bold_lead=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_lead:
        r = p.add_run(bold_lead + " "); r.bold = True
    p.add_run(text)

def figure(path, caption):
    doc.add_picture(path, width=Inches(6.7))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph(caption)
    c.runs[0].italic = True
    c.runs[0].font.size = Pt(9)

# ---------------- Title ----------------
if EMBED:
    h = doc.add_heading("Executive Summary", 1)
else:
    h = doc.add_heading("Executive Summary: Advertising Agency Prices, Trends and Outlook to October 2027", 0)
    for r in h.runs:
        r.font.size = Pt(20)
p = doc.add_paragraph()
r = p.add_run("Producer Price Index by Industry: Advertising Agencies (BLS series PCU541810541810), monthly, "
              "June 1995 to October 2026 (June 1995 = 100). Prepared December 2026.")
r.italic = True; r.font.size = Pt(9.5)

# ---------------- Bottom line ----------------
doc.add_heading("Bottom Line", 1 + L)
box = doc.add_table(rows=1, cols=1)
cell = box.rows[0].cells[0]
shade_cell(cell, "EAF2F8")
cell.paragraphs[0].text = ""
lines = [
    ("Prices are rising slowly and steadily. ", "Advertising agency prices are up 55% since 1995, but the "
     "underlying pace today is about 0.95% a year (0.12 index points a month)."),
    ("Outlook: about +0.9% over the next year. ", "The index is forecast to reach 156.2 in October 2027, up from "
     "154.8 in October 2026. There is an 80% chance it lands between 154.5 and 158.1 (-0.2% to +2.1%) and a 95% "
     "chance between 153.6 and 159.0 (-0.7% to +2.8%)."),
    ("A simple, adjusted model forecasts best. ", "Out of eight models tested, a random walk with drift that "
     "corrects for the one-off 2021-2022 surge was the most accurate a year ahead, and its forecast ranges were "
     "the best calibrated."),
]
for i, (lead, text) in enumerate(lines):
    para = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
    a = para.add_run(lead); a.bold = True; a.font.color.rgb = BLUE
    para.add_run(text)
    para.paragraph_format.space_after = Pt(5)
doc.add_paragraph()

figure("figures/exec1_outlook.png",
       "Figure 1. Monthly index values since 1995 and the forecast to October 2027 with 80% and 95% ranges. "
       "Dotted lines mark the three unusual episodes.")

# ---------------- Key findings ----------------
doc.add_heading("Key Findings", 1 + L)
bullet("The index has a strong upward trend and almost no seasonal pattern. Trend accounts for nearly all of "
       "its movement (trend strength 0.998 on a 0-1 scale); the seasonal pattern is worth less than 0.35 index "
       "points a year (seasonal strength 0.03). Price increases cluster slightly in January, consistent with "
       "annual fee resets.", "1. Steady trend, no meaningful seasonality.")
bullet("Month-to-month changes behave like random noise around a small positive average, so the best forecast "
       "is this month's value plus the average monthly increase (a 'random walk with drift'). More complex "
       "models, including ARIMA, exponential smoothing and seasonal decompositions, did not forecast better.",
       "2. Monthly changes are essentially unpredictable.")
bullet("October 2000 (+3.1%) came at the peak of the 2000 advertising boom. January 2020 (-1.6%) is listed by "
       "BLS among that month's price declines without a stated cause, and was followed by pandemic-era "
       "weakness. October 2021 to February 2022 saw a 3.4-point dip and then a 13-point rise. That surge "
       "coincided with BLS reorganising the industry's product indexes, a record rebound in ad spending and "
       "economy-wide inflation.", "3. Three unusual episodes in 31 years.")
bullet("The surge was a one-time step up of about 8.9 index points, not a change in the growth rate: average "
       "monthly growth was 0.122 points before October 2021 and 0.120 after 2022 (no significant difference). "
       "Including the surge in the average overstates future growth by about 20% (1.14% against 0.95% a "
       "year). Adjusting for it cut the average 12-month over-forecast from 0.45 to 0.15 index points.",
       "4. Correcting for the 2021-2022 surge matters.")
bullet("Standard ranges built on a normal distribution were far too wide: actual values fell inside the 80% "
       "range 96% of the time. Bootstrapped ranges from the surge-adjusted model hit close to their targets "
       "(82% and 93%) and are about one-third narrower, making them more useful for planning.",
       "5. Forecast ranges are now realistic.")

figure("figures/exec2_accuracy.png",
       "Figure 2. Forecast error of all eight models tested, scored on the same 33 monthly forecast dates "
       "(January 2024 to September 2026). The final model (blue) ties for best one month ahead and is clearly "
       "best twelve months ahead.")
figure("figures/exec3_intervals.png",
       "Figure 3. Reliability of forecast ranges: the share of outcomes that fell inside the 80% and 95% ranges, "
       "and the interval score, which rewards ranges that are narrow but still contain the outcome.")

# ---------------- Forecast table ----------------
doc.add_heading("Forecast", 1 + L)
table(["Month", "Forecast", "Change vs Oct 2026", "80% range", "95% range"], [
    ["Jan 2027", "155.1", "+0.2%", "154.3 - 156.1", "153.9 - 156.6"],
    ["Apr 2027", "155.5", "+0.5%", "154.3 - 156.8", "153.7 - 157.6"],
    ["Jul 2027", "155.9", "+0.7%", "154.4 - 157.5", "153.6 - 158.4"],
    ["Oct 2027", "156.2", "+0.9%", "154.5 - 158.1", "153.6 - 159.0"],
], widths=[1.0, 0.9, 1.4, 1.5, 1.5])

# ---------------- Implications ----------------
doc.add_heading("Implications and Recommendations", 1 + L)
bullet("Use roughly 1% a year as the baseline for agency price increases in budgets and contract reviews, "
       "with a plausible range of about -0.7% to +2.8% over the next 12 months.", "Planning baseline.")
bullet("History shows occasional sudden moves of 2% to 9% (three in 31 years). Contracts and budgets should "
       "allow for an unexpected step change even though the forecast assumes none.", "Allow for step changes.")
bullet("Re-run the model each month as new data are released, and check BLS PPI notices for changes to this "
       "industry's index structure. Any future one-off shift should be modelled as an adjustment, as was done "
       "for 2021-2022, rather than left in the growth average.", "Keep the model current.")

# ---------------- Caveats ----------------
doc.add_heading("Caveats", 1 + L)
bullet("The accuracy advantage of the final model is consistent but not statistically significant, because "
       "only 22 to 33 forecasts per horizon were available for testing since 2024.")
bullet("Explanations for the unusual episodes describe what happened at the same time; BLS does not publish "
       "causes for individual index movements.")
bullet("The forecast ranges assume the next year will look like the last three. A shock like 2000, 2020 or "
       "2021-2022 would fall outside them. A more cautious 95% range that keeps the full shock history is "
       "153.6 to 159.4.")
bullet("The index measures prices charged by advertising agencies (NAICS 541810). It is not seasonally "
       "adjusted and does not cover media costs paid to publishers or platforms.")

# ---------------- Method trail ----------------
doc.add_heading("How the Analysis Was Done", 1 + L)
doc.add_paragraph("Each step is documented with annotated, reproducible Python code "
                  + ("in Steps 1 to 9 below." if EMBED else "in the full report (PPI_Advertising_TimeSeries.docx)."))
table(["Step", "Question", "Answer"], [
    ["1-2", "What does the series look like?", "Steady upward trend with step jumps; three unusual episodes."],
    ["3", "Is it stationary? Autocorrelated?", "Not in levels; monthly changes are stationary and close to white noise."],
    ["4", "Is there seasonality? (STL, classical, ETS)", "Trend dominates; seasonality is negligible."],
    ["5", "Do the decompositions forecast well?", "None beat a simple random walk with drift."],
    ["6", "Random walk vs ARIMA vs damped trend?", "Random walk with drift is simplest and most accurate."],
    ["7", "How to handle the 2021-22 surge and the ranges?", "Surge adjustment plus bootstrapped ranges."],
    ["8-9", "Final model and outlook", "156.2 in Oct 2027 (95%: 153.6 - 159.0)."],
], widths=[0.5, 2.6, 3.6])

p = doc.add_paragraph()
r = p.add_run("Sources for event context: BLS PPI notices and detailed reports (2020, 2021); BLS series "
              "PCU5418105418104; MediaPost and AP coverage of 2000 and 2021 advertising spending. Full source "
              "list in Step 8" + ("." if EMBED else " of the full report."))
r.italic = True; r.font.size = Pt(8.5)

if not EMBED:
    doc.save("PPI_Advertising_Executive_Summary.docx")
    print("saved")
