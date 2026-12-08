"""Builds PPI_Advertising_Presentation.pptx on the Bentley Exec PhD template.
Run from ppi-advertising-ts/ after step09 and step10 (figures) have been run.
The skeleton (slide order and slide types) is made from the template beforehand."""
import copy
import sys
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE

SKELETON, OUT = sys.argv[1], sys.argv[2]
BLUE, NAVY, YELLOW, GREY = RGBColor(0x00, 0x75, 0xBF), RGBColor(0x20, 0x36, 0x61), RGBColor(0xFF, 0xCF, 0x05), RGBColor(0x7B, 0x84, 0x90)
DARK, WHITE, TINT, LIGHTGREY = RGBColor(0x33, 0x3F, 0x4C), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xE6, 0xF1, 0xF9), RGBColor(0xC9, 0xCE, 0xD4)

prs = Presentation(SKELETON)
S = list(prs.slides)

# ---------------------------------------------------------------- helpers
def ph(slide, idx):
    for p in slide.placeholders:
        if p.placeholder_format.idx == idx:
            return p
    raise KeyError(idx)

def remove(shape):
    shape._element.getparent().remove(shape._element)

from pptx.oxml.ns import qn
def nobullet(p):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "0"); pPr.set("indent", "0")
    for e in pPr.findall(qn("a:buNone")): pPr.remove(e)
    pPr.insert(0, pPr.makeelement(qn("a:buNone"), {}))

def fill(tf, paras, keep_style=True, bullets=True, default_color=None):
    """paras: list of paragraphs; each paragraph is a list of (text, opts) runs or a plain string.
    opts: size, bold, color, italic, space_after, align, level."""
    tf.clear()
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(para, str):
            para = [(para, {})]
        popts = para[0][1] if para else {}
        if "space_after" in popts:
            p.space_after = Pt(popts["space_after"])
        if "space_before" in popts:
            p.space_before = Pt(popts["space_before"])
        if "align" in popts:
            p.alignment = popts["align"]
        if not bullets:
            nobullet(p)
        for text, o in para:
            r = p.add_run()
            r.text = text
            f = r.font
            if "size" in o: f.size = Pt(o["size"])
            if "bold" in o: f.bold = o["bold"]
            if "italic" in o: f.italic = o["italic"]
            if "color" in o: f.color.rgb = o["color"]
            elif default_color is not None: f.color.rgb = default_color
            if "font" in o: f.name = o["font"]

def textbox(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    fill(tf, [[(t, {"font": "Arial", **o}) for t, o in (p if isinstance(p, list) else [(p, {})])] for p in paras])
    if name:
        tb.name = name
    return tb

def card(slide, x, y, w, h, number, label, num_color=BLUE, fill_color=TINT, num_size=28):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.08
    box.fill.solid(); box.fill.fore_color.rgb = fill_color
    box.line.fill.background()
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.15)
    fill(tf, [[(number, {"size": num_size, "bold": True, "color": num_color, "font": "Arial", "align": PP_ALIGN.LEFT})],
              [(label, {"size": 13, "color": DARK, "font": "Arial", "align": PP_ALIGN.LEFT})]])
    return box

def table(slide, x, y, w, rows, col_w, size=13, header=True, row_h=0.36):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            hdr = header and i == 0
            fill(c.text_frame, [[(str(val), {"size": size, "bold": hdr or (j == 0 and not header),
                                              "color": WHITE if hdr else DARK, "font": "Arial"})]])
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if hdr else (TINT if i % 2 == 1 else WHITE)
    return t

def style_chart(chart, size=12):
    chart.font.name = "Arial"
    chart.font.size = Pt(size)
    chart.font.color.rgb = DARK

def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

# ---------------------------------------------------------------- 1. Cover
s = S[0]
fill(ph(s, 0).text_frame, ["Forecasting Advertising Agency Prices: A Time Series Analysis"])
fill(ph(s, 1).text_frame, ["December 2026", "Presented by Jeff Riggs"])
notes(s, "Time series analysis of the U.S. Producer Price Index for advertising agencies, June 1995 to October 2026, "
         "with a forecast to October 2027.")

# ---------------------------------------------------------------- 2. Executive summary
s = S[1]
fill(ph(s, 1).text_frame, ["Executive Summary"])
B = {"space_after": 10}
fill(ph(s, 10).text_frame, default_color=DARK, paras=[
    [("Prices rise slowly and steadily. ", {**B, "bold": True, "color": NAVY}),
     ("Up 55% since 1995, but the underlying pace today is about 1% a year.", {})],
    [("Monthly changes are essentially random. ", {**B, "bold": True, "color": NAVY}),
     ("A simple random walk with drift beat seven more complex models.", {})],
    [("A one-off surge distorted the trend. ", {**B, "bold": True, "color": NAVY}),
     ("Correcting the 2021-22 jump lowered the growth estimate by 20% and improved accuracy.", {})],
    [("Outlook: +0.9% by October 2027. ", {**B, "bold": True, "color": NAVY}),
     ("Forecast 156.2, with a 95% range of 153.6 to 159.0.", {})],
])
fill(ph(s, 11).text_frame, bullets=False, paras=[
    [("156.2", {"size": 48, "bold": True, "color": YELLOW, "space_before": 30})],
    [("Forecast index for October 2027 (+0.9%)", {"size": 16, "color": WHITE, "space_after": 26})],
    [("0.95%", {"size": 48, "bold": True, "color": YELLOW})],
    [("Underlying annual price growth", {"size": 16, "color": WHITE, "space_after": 26})],
    [("1 of 8", {"size": 48, "bold": True, "color": YELLOW})],
    [("Models tested: the simplest, surge-adjusted model forecast best", {"size": 16, "color": WHITE})],
])
notes(s, "Three messages: prices grow about 1% a year; the best forecaster is simple; adjusting for the 2021-22 surge matters. "
         "The forecast for October 2027 is 156.2, up 0.9%, with a 95% range of 153.6 to 159.0.")

# ---------------------------------------------------------------- dividers
for i, t in [(2, "The Dataset"), (5, "Exploring the Series"), (9, "Forecasting Models"),
             (13, "Results and Recommendations"), (16, "Thank You — Questions?")]:
    fill(ph(S[i], 0).text_frame, [t])
notes(S[2], "First, what the data are and what they look like.")
notes(S[5], "Next, the statistical properties that guide model choice: stationarity, autocorrelation and seasonality.")
notes(S[9], "Then the forecasting models, how they were tested, and two improvements.")
notes(S[13], "Finally, the forecast and what it means for planning.")
notes(S[16], "Full annotated Python code and output are in the accompanying Word report.")

# ---------------------------------------------------------------- 4. Dataset at a glance
s = S[3]
fill(ph(s, 0).text_frame, ["Dataset at a Glance"])
remove(ph(s, 1))
table(s, 0.57, 1.55, 5.2, [
    ["Source", "U.S. Bureau of Labor Statistics (via FRED)"],
    ["Series", "PPI by Industry: Advertising Agencies (PCU541810541810)"],
    ["Measures", "Prices agencies charge for their services (NAICS 541810)"],
    ["Frequency", "Monthly, not seasonally adjusted"],
    ["Period", "June 1995 to October 2026"],
    ["Observations", "377, no missing values"],
    ["Base", "June 1995 = 100"],
    ["Range", "100.0 to 154.8 (mean 129.0)"],
    ["Total change", "+54.8%, about 1.4% a year"],
], col_w=[1.45, 3.75], size=12, header=False, row_h=0.5)
y = (pd.read_csv("data/PCU541810541810.csv", parse_dates=["observation_date"],
                 index_col="observation_date")["PCU541810541810"])
cd = CategoryChartData()
cd.categories = list(y.index.to_pydatetime())
cd.add_series("PPI: Advertising Agencies", [round(v, 3) for v in y.values])
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(6.1), Inches(1.45), Inches(6.7), Inches(4.85), cd)
ch = gf.chart
style_chart(ch)
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "Monthly index, June 1995 = 100"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
ln = ch.plots[0].series[0]
ln.format.line.color.rgb = NAVY
ln.format.line.width = Pt(1.75)
ln.smooth = False
ca = ch.category_axis
ca.tick_labels.number_format = "yyyy"
ca.tick_labels.number_format_is_linked = False
ca.format.line.color.rgb = LIGHTGREY
ca.major_tick_mark = 2  # outside
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 95, 160
va.major_gridlines.format.line.color.rgb = LIGHTGREY
va.format.line.fill.background()
# yearly ticks every 5 years
from lxml import etree
cax = ca._element
for tag, val in [("c:baseTimeUnit", "months"), ("c:majorUnit", "5"), ("c:majorTimeUnit", "years")]:
    el = cax.find("{http://schemas.openxmlformats.org/drawingml/2006/chart}" + tag.split(":")[1])
    if el is None:
        el = etree.SubElement(cax, "{http://schemas.openxmlformats.org/drawingml/2006/chart}" + tag.split(":")[1])
    el.set("val", val)
notes(s, "377 monthly observations, no gaps. The index measures what advertising agencies charge, not media costs. "
         "Prices are up 55% in 31 years, but with flat stretches and a few sharp jumps.")

# ---------------------------------------------------------------- 5. Three unusual episodes
s = S[4]
fill(ph(s, 1).text_frame, ["Three Unusual Episodes"])
body = ph(s, 10)
x, yy, w = body.left, body.top, body.width
remove(body)
s.shapes.add_picture("figures/deck_episodes.png", x, yy, width=w)
H = {"size": 15, "bold": True, "color": YELLOW}
T = {"size": 14, "color": WHITE, "space_after": 14}
fill(ph(s, 11).text_frame, bullets=False, paras=[
    [("A   October 2000: +3.1%", H)],
    [("Peak of the 2000 ad boom: U.S. ad spending rose about 13%, led by dot-com advertisers, "
      "the presidential election and the Sydney Olympics.", T)],
    [("B   January 2020: −1.6%", H)],
    [("Listed by BLS among that month's price declines without a stated cause. It came before "
      "COVID-19 and was followed by pandemic-era weakness.", T)],
    [("C   Oct 2021 – Feb 2022: −3.4, then +13.0 points", H)],
    [("BLS reorganised the industry's sub-indexes at this time. It coincided with a record ad rebound "
      "(about +22% in 2021) and economy-wide inflation.", T)],
    [("These are context, not confirmed causes: BLS does not publish reasons for individual index moves.",
      {"size": 11, "italic": True, "color": WHITE})],
])
notes(s, "Three episodes stand out in 31 years. The 2021-22 surge matters most for forecasting because it is "
         "recent and large; it is treated as a one-off shift later in the analysis.")

# ---------------------------------------------------------------- 7. Stationarity
s = S[6]
fill(ph(s, 0).text_frame, ["Monthly Changes Are Random Noise"])
remove(ph(s, 1))
table(s, 0.57, 1.5, 7.0, [
    ["Series", "ADF p", "KPSS p", "Ljung-Box p", "Verdict"],
    ["Index level", "0.40", "< 0.01", "< 0.001", "Not stationary"],
    ["Monthly change", "< 0.001", "> 0.10", "0.72", "Stationary; white noise"],
], col_w=[1.65, 1.0, 1.0, 1.25, 2.1], size=12, row_h=0.4)
textbox(s, 7.9, 1.42, 4.9, 1.4, [
    [("One difference is enough (d = 1). ", {"size": 14, "bold": True, "color": NAVY}),
     ("What remains is almost pure noise around a small positive average, so the best guess for next month is "
      "this month plus average growth.", {"size": 14, "color": DARK})]])
s.shapes.add_picture("figures/deck_acf.png", Inches(0.9), Inches(3.0), height=Inches(3.45))
notes(s, "ADF assumes non-stationarity and KPSS assumes stationarity; using both, the level is non-stationary and the "
         "monthly change is stationary. The Ljung-Box test finds no autocorrelation left in the monthly changes, "
         "the signature of a random walk with drift.")

# ---------------------------------------------------------------- 8. Decomposition
s = S[7]
fill(ph(s, 0).text_frame, ["Trend Dominates; Seasonality Is Negligible"])
remove(ph(s, 1))
s.shapes.add_picture("figures/deck_stl.png", Inches(0.9), Inches(1.45), height=Inches(3.5))
for i, (n, l) in enumerate([("0.998", "Trend strength (0 to 1 scale)"),
                            ("0.03", "Seasonal strength (0 to 1 scale)"),
                            ("< 0.35 pts", "Typical seasonal swing a year, against a 55-point rise")]):
    card(s, 0.9 + i * 3.95, 5.15, 3.65, 1.25, n, l)
notes(s, "STL, classical and ETS decompositions all agree: the trend explains nearly everything. Prices tend to rise "
         "slightly more in January, consistent with annual fee resets, but the effect is tiny.")

# ---------------------------------------------------------------- 9. Decomposition methods compared
s = S[8]
fill(ph(s, 1).text_frame, ["Comparing STL, Classical and ETS"])
M = {"size": 15, "bold": True, "color": NAVY}
D = {"size": 14, "space_after": 12}
fill(ph(s, 10).text_frame, default_color=DARK, paras=[
    [("STL ", M), ("Smooths with local regression; the seasonal pattern may change over time and outliers can be "
                   "down-weighted. Best for exploration and spotting outliers.", D)],
    [("Classical ", M), ("A moving-average trend plus fixed seasonal indices. Simple and transparent. Best for "
                         "stable seasonal patterns.", D)],
    [("ETS ", M), ("A state-space exponential smoothing model with forecasts and prediction intervals. Best for "
                   "forecasting and comparing model structures.", D)],
])
W = {"size": 14, "color": WHITE, "space_after": 10}
fill(ph(s, 11).text_frame, bullets=False, paras=[
    [("How they forecast", {"size": 18, "bold": True, "color": YELLOW, "space_after": 12})],
    [("24-month hold-out error (RMSE): ETS 1.48, classical 1.72, STL 1.81. A plain random walk with drift scored 1.50.", W)],
    [("Rolling forecasts: classical matched the random walk; ETS and STL did worse.", W)],
    [("AIC and BIC: the random walk with drift was best; seasonal terms did not earn their extra parameters.", W)],
    [("Verdict", {"size": 18, "bold": True, "color": YELLOW, "space_before": 10, "space_after": 8})],
    [("No decomposition beat the simple random walk. Seasonality adds noise, not signal, so the forecasting "
      "models that follow are non-seasonal.", {"size": 14, "color": WHITE})],
])
notes(s, "Each decomposition was turned into a forecaster and compared on residuals, out-of-sample error "
         "(MAE, RMSE, MAPE) and information criteria.")

# ---------------------------------------------------------------- 11. Model accuracy
s = S[10]
fill(ph(s, 0).text_frame, ["A Simple, Adjusted Model Forecasts Best"])
remove(ph(s, 1))
acc = [("RW + post-2022 drift", 0.423, 0.870), ("Seasonal ETS(A,Ad,A)", 0.438, 0.826),
       ("Damped trend", 0.420, 0.819), ("ARIMA(0,1,2) + drift", 0.422, 0.808),
       ("Classical + drift", 0.430, 0.797), ("RW + drift (full sample)", 0.413, 0.796),
       ("STL + drift", 0.492, 0.796), ("RW + drift + surge terms", 0.414, 0.673)]
cd = CategoryChartData()
cd.categories = [a[0] for a in acc]
cd.add_series("1 month ahead", [a[1] for a in acc])
cd.add_series("12 months ahead", [a[2] for a in acc])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.57), Inches(1.45), Inches(8.2), Inches(5.0), cd)
ch = gf.chart
style_chart(ch, 12)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.has_title = True
ch.chart_title.text_frame.text = "Forecast error (RMSE, index points; lower is better)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
plot = ch.plots[0]
plot.gap_width = 60
plot.overlap = -10
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = "0.00"
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(11)
plot.series[0].format.fill.solid(); plot.series[0].format.fill.fore_color.rgb = LIGHTGREY
plot.series[1].format.fill.solid(); plot.series[1].format.fill.fore_color.rgb = GREY
pt = plot.series[1].points[len(acc) - 1]
pt.format.fill.solid(); pt.format.fill.fore_color.rgb = BLUE
pt0 = plot.series[0].points[len(acc) - 1]
pt0.format.fill.solid(); pt0.format.fill.fore_color.rgb = RGBColor(0x8C, 0xC4, 0xE8)
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 1.0
va.has_major_gridlines = False
va.visible = False
ch.category_axis.format.line.color.rgb = LIGHTGREY
textbox(s, 9.1, 1.6, 3.7, 4.8, [
    [("Same test for every model: ", {"size": 14, "bold": True, "color": NAVY}),
     ("33 monthly forecast dates, January 2024 to September 2026.", {"size": 14, "color": DARK, "space_after": 14})],
    [("12 months ahead, ", {"size": 14, "bold": True, "color": NAVY}),
     ("the surge-adjusted random walk is clearly best: 0.67 against 0.80 to 0.87.", {"size": 14, "color": DARK, "space_after": 14})],
    [("1 month ahead, ", {"size": 14, "bold": True, "color": NAVY}),
     ("all models are within 0.08 points of each other.", {"size": 14, "color": DARK, "space_after": 14})],
    [("The ranking is consistent but not statistically significant, because the test window is short.",
      {"size": 12, "italic": True, "color": GREY})],
])
notes(s, "Eight models: three decomposition-based, ARIMA, damped trend, and three versions of the random walk with drift. "
         "RW = random walk. The final model is highlighted in blue.")

# ---------------------------------------------------------------- 12. Surge
s = S[11]
fill(ph(s, 1).text_frame, ["Correcting for the 2021–22 Surge"])
fill(ph(s, 10).text_frame, default_color=DARK, paras=[
    [("The surge was a one-time step up, not faster growth.", {"size": 16, "bold": True, "color": NAVY, "space_after": 12})],
    [("Two intervention terms were added to the random walk: a ramp for November 2021 to February 2022 and a "
      "one-month dip for October 2021.", {"size": 14, "space_after": 10})],
    [("Average monthly growth was 0.122 points before October 2021 and 0.120 after 2022, statistically the same "
      "(p = 0.97).", {"size": 14, "space_after": 10})],
    [("Leaving the surge in the average overstated growth by about 20% and made forecasts run high.", {"size": 14})],
])
fill(ph(s, 11).text_frame, bullets=False, paras=[
    [("8.85 points", {"size": 40, "bold": True, "color": YELLOW, "space_before": 24})],
    [("One-time level shift (95% CI 7.1 to 10.6)", {"size": 16, "color": WHITE, "space_after": 24})],
    [("0.146 → 0.122", {"size": 40, "bold": True, "color": YELLOW})],
    [("Drift, index points a month, before and after the correction", {"size": 16, "color": WHITE, "space_after": 24})],
    [("0.45 → 0.15", {"size": 40, "bold": True, "color": YELLOW})],
    [("Average 12-month over-forecast, index points", {"size": 16, "color": WHITE})],
])
notes(s, "A second option, estimating the drift from post-2022 data only, gave a similar growth rate but was too noisy "
         "with only 46 months of data, so the intervention approach was chosen.")

# ---------------------------------------------------------------- 13. Forecast ranges
s = S[12]
fill(ph(s, 0).text_frame, ["Forecast Ranges Are Now Realistic"])
remove(ph(s, 1))
cd = CategoryChartData()
cd.categories = ["80% range", "95% range"]
cd.add_series("Target", [80, 95])
cd.add_series("Step 6 approach (normal ranges)", [96.5, 100.0])
cd.add_series("Final model (bootstrap ranges)", [81.6, 93.0])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.57), Inches(1.45), Inches(7.3), Inches(5.0), cd)
ch = gf.chart
style_chart(ch, 12)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.BOTTOM
ch.legend.include_in_layout = False
ch.has_title = True
ch.chart_title.text_frame.text = "How often the actual value fell inside the range (%)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
plot = ch.plots[0]
plot.gap_width = 70
plot.overlap = -5
plot.has_data_labels = True
plot.data_labels.number_format = '0"%"'
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(11)
for ser, col in zip(plot.series, [LIGHTGREY, GREY, BLUE]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 50, 105
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = LIGHTGREY
va.format.line.fill.background()
va.tick_labels.font.size = Pt(11)
card(s, 8.3, 1.55, 4.5, 1.45, "4.77 → 3.15", "Interval score (lower is better): about one-third better")
card(s, 8.3, 3.2, 4.5, 1.45, "8.1 → 5.4 points", "Width of the 95% range for October 2027")
textbox(s, 8.3, 4.85, 4.5, 1.6, [
    [("How: ", {"size": 13, "bold": True, "color": NAVY}),
     ("simulate 10,000 future paths by resampling the surge-adjusted model's last 36 monthly errors, "
      "instead of assuming normal errors.", {"size": 13, "color": DARK})]])
notes(s, "The old ranges were far too wide because the shocks inflated the estimated variance. After the surge "
         "adjustment, bootstrapped ranges hit close to their targets. Coverage figures are based on 22 to 33 test "
         "forecasts per horizon, so treat them as approximate.")

# ---------------------------------------------------------------- 15. Outlook
s = S[14]
fill(ph(s, 0).text_frame, ["Outlook to October 2027"])
remove(ph(s, 1))
s.shapes.add_picture("figures/deck_forecast.png", Inches(0.57), Inches(1.45), width=Inches(7.7))
table(s, 8.55, 1.55, 4.25, [
    ["Month", "Forecast", "95% range"],
    ["Jan 2027", "155.1", "153.9 – 156.6"],
    ["Apr 2027", "155.5", "153.7 – 157.6"],
    ["Jul 2027", "155.9", "153.6 – 158.4"],
    ["Oct 2027", "156.2", "153.6 – 159.0"],
], col_w=[1.2, 1.15, 1.9], size=12, row_h=0.4)
card(s, 8.55, 3.8, 4.25, 1.2, "+0.9%", "Expected change, October 2026 to October 2027")
card(s, 8.55, 5.2, 4.25, 1.2, "−0.7% to +2.8%", "95% range for the change over the next 12 months", num_size=24)
notes(s, "Final model: random walk with drift plus surge terms, with bootstrapped ranges. The dashed line is the "
         "forecast; the solid line is the model fitted to the data.")

# ---------------------------------------------------------------- 16. Implications
s = S[15]
fill(ph(s, 1).text_frame, ["Implications and Next Steps"])
R = {"size": 15, "bold": True, "color": NAVY}
fill(ph(s, 10).text_frame, default_color=DARK, paras=[
    [("Plan on about 1% a year. ", R), ("Use this as the baseline for agency price increases in budgets and "
                                       "contract reviews.", {"size": 14, "space_after": 12})],
    [("Allow for step changes. ", R), ("Moves of 2% to 9% happened three times in 31 years; the forecast "
                                       "assumes none.", {"size": 14, "space_after": 12})],
    [("Keep the model current. ", R), ("Refresh it monthly, and treat any future one-off shift as an "
                                       "adjustment rather than part of the trend.", {"size": 14})],
])
C = {"size": 14, "color": WHITE, "space_after": 12}
fill(ph(s, 11).text_frame, bullets=False, paras=[
    [("Caveats", {"size": 18, "bold": True, "color": YELLOW, "space_after": 14, "space_before": 10})],
    [("The final model's accuracy edge is consistent but not statistically significant (22 to 33 test forecasts).", C)],
    [("Explanations of the unusual episodes are context, not confirmed causes.", C)],
    [("The ranges assume the next year resembles the last three. A cautious 95% range that keeps the full shock "
      "history is 153.6 to 159.4.", C)],
    [("The index covers agency fees only, not media costs, and is not seasonally adjusted.", {"size": 14, "color": WHITE})],
])
notes(s, "Close with the planning baseline and the main limitations.")

# ---------------------------------------------------------------- Speaker notes (talk track for every slide)
NOTES = {
0: """Good morning. Today I'll walk through a time series analysis of what advertising agencies charge for their services, using the U.S. Producer Price Index, and give a forecast through October 2027.

The goal is practical: a reliable baseline for budgeting agency fees, and an honest sense of how uncertain that baseline is.

Everything shown here is reproducible. The annotated Python code and full output are in the accompanying Word report.""",
1: """If you remember one slide, make it this one.

First, prices rise slowly and steadily. The index is up about 55% since 1995, but the underlying pace today is just under 1% a year.

Second, month-to-month changes are essentially random. Because of that, the simplest model, a random walk with drift, beat seven more complex alternatives.

Third, the 2021-22 jump was a one-off step, not faster growth. Treating it that way cut the growth estimate by about 20% and made the forecasts more accurate.

Bottom line: we expect the index at about 156.2 in October 2027, up 0.9%, with a 95% range of 153.6 to 159.0.""",
2: """Let's start with the data itself: what it measures and what it looks like over 31 years.""",
3: """The series is the Bureau of Labor Statistics Producer Price Index for advertising agencies, NAICS 541810, downloaded from FRED.

It measures the prices agencies charge for their services. It does not measure media costs paid to publishers or platforms.

We have 377 monthly observations from June 1995 to October 2026 with no gaps. The index starts at 100 and ends at 154.8, so prices rose about 55% in total, or roughly 1.4% a year on average.

On the chart, notice the pattern: long flat stretches, steady climbs, and a few sharp jumps. The biggest is the step up in late 2021 and early 2022, which will matter a lot later. The series is not seasonally adjusted, so we checked for seasonality ourselves.""",
4: """Three episodes stand out in 31 years.

A: October 2000, up 3.1% in one month. This was the peak of the 2000 advertising boom. U.S. ad spending grew about 13% that year, helped by dot-com advertisers, the presidential election and the Sydney Olympics.

B: January 2020, down 1.6%. BLS listed it among that month's declines without a stated cause. It came before COVID-19, and pandemic-era weakness followed.

C: October 2021 to February 2022, a dip of 3.4 points and then a rise of 13 points. BLS reorganised the industry's sub-indexes at this time, and it coincided with a record advertising rebound of about 22% in 2021 and broad inflation.

An important caveat: these are context, not proven causes. BLS does not publish reasons for individual index moves. Episode C is the one we model explicitly, because it is recent and large.""",
5: """Next, the statistical properties of the series. These decide which kinds of model are appropriate.""",
6: """We ran two complementary tests. The ADF test starts by assuming the series is non-stationary. The KPSS test starts by assuming it is stationary. Using both protects against a misleading single result.

In levels, the series is clearly not stationary. The ACF on the left decays very slowly, the classic signature of a trending series.

After one difference, which is simply the month-to-month change, both tests agree the series is stationary. The Ljung-Box test, with p = 0.72, finds no autocorrelation left. The right-hand chart shows almost every bar inside the band.

In plain terms, monthly changes are random noise around a small positive average. That is a random walk with drift, and it means the best forecast for next month is this month plus the average monthly increase.""",
7: """We decomposed the series three ways: STL, classical moving-average and ETS. All three tell the same story.

The trend explains nearly everything. Trend strength is 0.998 on a 0-to-1 scale.

Seasonal strength is only 0.03. The seasonal swing is under about a third of a point a year, compared with a 55-point rise. There is a slight tendency for prices to rise in January, consistent with annual fee resets, but it is too small to matter for forecasting.

The remainder panel on the right shows where the shocks are: around 2000-2001 and, most clearly, 2021-22.""",
8: """Each method has its place.

STL uses local regression, lets the seasonal pattern change over time, and can down-weight outliers. It is best for exploring the data and spotting unusual points.

Classical decomposition is the simplest and most transparent, and is best when the seasonal pattern is stable.

ETS is a full statistical model with forecasts and prediction intervals, so it is best for forecasting and comparing model structures.

We turned each into a forecaster and tested them on hold-out data, rolling forecasts and AIC/BIC. None beat a plain random walk with drift. Seasonality added noise rather than signal, so the forecasting models that follow are non-seasonal.""",
9: """Now the forecasting models: how we tested them, and two improvements that made the final model better.""",
10: """This is the head-to-head comparison. All eight models were tested the same way: forecasts made from 33 monthly starting points between January 2024 and September 2026, then compared with what actually happened.

The light bars are one month ahead. Every model is within about 0.08 index points of the others, so for next month the choice of model barely matters.

The dark bars are twelve months ahead, which is what matters for budgeting. Here the surge-adjusted random walk, highlighted in blue, is clearly best: an error of 0.67 against 0.80 to 0.87 for the others.

For transparency: the ranking is consistent, but with a short test window the differences are not statistically significant. The simple model wins on accuracy and on parsimony.""",
11: """Why does the surge adjustment help so much?

The 2021-22 jump was a one-time step up in the level, not a change in the growth rate. Monthly growth averaged 0.122 points before October 2021 and 0.120 after 2022, statistically identical (p = 0.97).

If you simply average every monthly change since 1995, the surge gets spread across the whole history and inflates the drift to 0.146, about 20% too high. Forecasts then run high year after year.

So we added two intervention terms: a ramp for November 2021 to February 2022, estimated at a one-time shift of 8.85 points, and a one-month dip for October 2021.

The result: the average 12-month over-forecast fell from 0.45 to 0.15 points.

We also tried estimating the drift from post-2022 data only. It gave a similar rate but was noisier, with only 46 months of data, so we chose the intervention approach.""",
12: """The second improvement is the forecast ranges.

Standard ranges assume normally distributed errors with a variance estimated from the whole history. Because of the shocks, that variance was inflated, so the ranges were far too wide. The 80% range actually captured 97% of outcomes, and the 95% range captured 100%. Ranges that wide are safe but not useful.

Instead, we simulated 10,000 future paths by resampling the model's last 36 monthly errors: a bootstrap. The new ranges hit close to target, 82% for the 80% range and 93% for the 95% range.

The interval score, which rewards ranges that are narrow but still contain the outcome, improved by about a third. The 95% range for October 2027 narrowed from 8.1 to 5.4 points.

These coverage figures come from 22 to 33 test forecasts, so treat them as approximate.""",
13: """Finally, what this means: the forecast and its implications.""",
14: """Here is the final model: a random walk with drift, plus the surge terms, with bootstrapped ranges.

The dots are actual values, the solid line is the fitted model, and the dashed line is the forecast, with the 80% and 95% ranges shaded.

The index stands at 154.8 in October 2026. We expect about 155.1 in January 2027, 155.5 in April, 155.9 in July and 156.2 in October 2027.

That is an expected increase of about 0.9% over the next twelve months. The 95% range runs from a decline of 0.7% to an increase of 2.8%.

Note how the range widens over time. Uncertainty compounds the further out we forecast.""",
15: """Three practical recommendations.

First, plan on about 1% a year as the baseline for agency price increases, in budgets and in contract reviews.

Second, allow for step changes. Moves of 2% to 9% happened three times in 31 years, and the forecast assumes none, so build in contingency.

Third, keep the model current. Refresh it monthly as BLS publishes new data, and treat any future one-off shift as an adjustment rather than letting it distort the trend.

On the right are the main caveats. The accuracy edge is consistent but not statistically significant. The episode explanations are context, not confirmed causes. The ranges assume the next year looks like the last three; a more cautious 95% range that keeps the full shock history is 153.6 to 159.4. And the index covers agency fees only, not media costs.""",
16: """Thank you. I'm happy to take questions.

Useful backup points if asked:
- Why not ARIMA? ARIMA(0,1,2) was tested. It added parameters without improving accuracy, because monthly changes show no autocorrelation.
- Why not seasonal models? Seasonal strength is only 0.03; seasonal ETS did worse at 12 months.
- Why a 36-month bootstrap window? It reflects the post-surge regime; using the full history gives the more cautious range of 153.6 to 159.4.
- Reproducibility: all code, output and figures are in the Word report, Steps 1 to 10.""",
}
for i, text in NOTES.items():
    notes(S[i], text)

prs.save(OUT)
print("saved", OUT)
