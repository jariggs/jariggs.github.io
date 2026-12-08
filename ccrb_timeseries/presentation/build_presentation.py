"""
Build the CCRB time-series presentation from the Bentley Executive PhD
template, using the figures produced by steps 1-19.

Run from the ccrb_timeseries folder:
    python presentation/build_presentation.py
Output: CCRB_TimeSeries_Presentation.pptx
Speaker notes come from presentation/talk_track.py.
"""

import copy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from PIL import Image

TEMPLATE = "presentation/template.pptx"
OUT = "CCRB_TimeSeries_Presentation.pptx"

BLUE = RGBColor(0x00, 0x75, 0xBF)      # template colours
NAVY = RGBColor(0x00, 0x4A, 0x80)
YELLOW = RGBColor(0xFF, 0xCF, 0x05)
GREY = RGBColor(0x5F, 0x67, 0x72)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1F, 0x29, 0x37)

# Template layouts used
L_DIVIDER, L_TWO_COL, L_CONTENT, L_TEXT_STAT, L_COVER_BLUE, L_STAT = 1, 2, 8, 12, 16, 19

prs = Presentation(TEMPLATE)

# ---------------------------------------------------------------------------
# Remove the template's sample slides 2-4 (slide 1, the cover, is reused)
# ---------------------------------------------------------------------------
sld_ids = prs.slides._sldIdLst
for sld in list(sld_ids)[1:]:
    prs.part.drop_rel(sld.get(qn("r:id")))
    sld_ids.remove(sld)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def ph(slide, idx):
    for p in slide.placeholders:
        if p.placeholder_format.idx == idx:
            return p
    raise KeyError(idx)


def drop_ph(slide, idx):
    p = ph(slide, idx)
    p._element.getparent().remove(p._element)


def set_bullet(paragraph, char="•", level=0):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.25 + 0.25 * level))))
    pPr.set("indent", str(int(-Inches(0.22))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    buFont = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
    buChar = pPr.makeelement(qn("a:buChar"), {"char": char})
    pPr.append(buFont)
    pPr.append(buChar)


def no_bullet(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", "0")
    pPr.set("indent", "0")
    for tag in ("a:buChar", "a:buAutoNum", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    if pPr.find(qn("a:buNone")) is None:
        pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def fill(tf, items, size=15, color=None, space_after=6, bullets=True, bold_lead=True):
    """items: list of str or (lead, rest) or ("__h", heading)."""
    tf.clear()
    tf.word_wrap = True
    first = True
    for it in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(space_after)
        if isinstance(it, tuple) and it[0] == "__h":
            r = p.add_run()
            r.text = it[1]
            r.font.bold = True
            r.font.size = Pt(size + 1)
            if color is not None:
                r.font.color.rgb = color
            no_bullet(p)
            continue
        level = 0
        if isinstance(it, tuple) and it[0] == "__sub":
            level, it = 1, it[1]
        if isinstance(it, tuple):
            r = p.add_run()
            r.text = it[0]
            r.font.bold = bold_lead
            r.font.size = Pt(size)
            if color is not None:
                r.font.color.rgb = color
            r2 = p.add_run()
            r2.text = it[1]
            r2.font.size = Pt(size)
            if color is not None:
                r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = it
            r.font.size = Pt(size - (1 if level else 0))
            if color is not None:
                r.font.color.rgb = color
        if bullets:
            set_bullet(p, "–" if level else "•", level)
        else:
            no_bullet(p)


def textbox(slide, x, y, w, h, items, size=15, color=DARK, bullets=True, anchor=None,
            align=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    fill(tf, items, size=size, color=color, bullets=bullets)
    if anchor:
        tf.vertical_anchor = anchor
    if align is not None:
        for p in tf.paragraphs:
            p.alignment = align
    return tb


def picture(slide, path, x, y, w, h, align="right"):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio."""
    W, H = Image.open(path).size
    scale = min(w / W, h / H)
    pw, phh = W * scale, H * scale
    px = x + (w - pw) if align == "right" else (x + (w - pw) / 2 if align == "center" else x)
    py = y + (h - phh) / 2 if align != "top" else y
    return slide.shapes.add_picture(path, Inches(px), Inches(py), Inches(pw), Inches(phh))


def caption(slide, x, y, w, text):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.3))
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(10)
    r.font.italic = True
    r.font.color.rgb = GREY


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def title_only(title):
    s = prs.slides.add_slide(prs.slide_layouts[L_CONTENT])
    ph(s, 0).text = title
    for r in ph(s, 0).text_frame.paragraphs[0].runs:
        r.font.size = Pt(26)
    return s


def content(title, bullets_, img, cap=None, text_w=4.6, size=15, note=""):
    """Title, bullet column on the left (template body placeholder), figure right."""
    s = title_only(title)
    body = ph(s, 1)
    body.left, body.top = Inches(0.57), Inches(1.45)
    body.width, body.height = Inches(text_w), Inches(4.75)
    fill(body.text_frame, bullets_, size=size)
    fx = 0.57 + text_w + 0.25
    picture(s, img, fx, 1.3, 12.83 - fx, 4.85)
    if cap:
        caption(s, fx, 6.12, 12.83 - fx, cap)
    if note:
        notes(s, note)
    return s


def divider(text, note=""):
    s = prs.slides.add_slide(prs.slide_layouts[L_DIVIDER])
    ph(s, 0).text = text
    if note:
        notes(s, note)
    return s


def two_col(title, left, right_head, right, size=14, rsize=14, note=""):
    s = prs.slides.add_slide(prs.slide_layouts[L_TWO_COL])
    ph(s, 1).text = title
    for r in ph(s, 1).text_frame.paragraphs[0].runs:
        r.font.size = Pt(26)
    fill(ph(s, 10).text_frame, left, size=size, color=DARK)
    fill(ph(s, 11).text_frame, [("__h", right_head)] + right, size=rsize, color=WHITE)
    # set all four: setting only some on an inherited placeholder gives it zero size
    p11 = ph(s, 11)
    p11.left, p11.top, p11.width, p11.height = Inches(7.28), Inches(1.15), Inches(5.58), Inches(5.0)
    if note:
        notes(s, note)
    return s


# ---------------------------------------------------------------------------
# 1. Cover (template slide 1)
# ---------------------------------------------------------------------------
cover = prs.slides[0]
ph(cover, 0).text = "When Do NYC Police Complaint Incidents Happen?"
ph(cover, 0).text_frame.paragraphs[0].runs[0].font.size = Pt(30)
p = ph(cover, 0).text_frame.add_paragraph()
p.space_before = Pt(6)
r = p.add_run()
r.text = "A time-series analysis of CCRB incident dates, 2000–2026"
r.font.size = Pt(20)
r.font.bold = False
body = ph(cover, 1).text_frame
body.paragraphs[0].runs[0].text = "December 8, 2026"
for extra in body.paragraphs[0].runs[1:]:
    extra.text = ""
body.paragraphs[1].runs[0].text = "Presented by Jeff Riggs"
for extra in body.paragraphs[1].runs[1:]:
    extra.text = ""
for para in body.paragraphs[2:]:
    para._p.getparent().remove(para._p)
notes(cover, "This project analyses the dates of incidents behind complaints filed with "
      "New York City's Civilian Complaint Review Board, 2000-2026: what explains busy and "
      "quiet days, and how well future days can be predicted.")

# ---------------------------------------------------------------------------
# 2. Overview
# ---------------------------------------------------------------------------
two_col(
    "Questions, data and approach",
    [("Question 1 – Explain: ", "what drives day-to-day variation in complaint incidents?"),
     ("Question 2 – Predict: ", "how well can future daily counts be forecast?"),
     ("Data: ", "135,718 CCRB complaint incidents with a date, 1 Jan 2000 – 26 Oct 2026, "
                "aggregated to daily counts"),
     ("Methods: ", "EDA, ACF/PACF and stationarity tests, MSTL decomposition, "
                   "Poisson and negative binomial regression, rolling-origin backtest"),
     ("Tools: ", "Python – pandas, statsmodels, holidays, LightGBM, matplotlib")],
    "Headline results",
    ["Long-run level shifts are the largest source of variation",
     "Strong weekly cycle: Wednesday ≈ 1.5× Monday (before 2020)",
     "Christmas and Thanksgiving ≈ half a normal day; Labor Day and New Year's Day ≈ 1.5×",
     "Counts are overdispersed: negative binomial beats Poisson",
     "Forecast for Thu 31 Dec 2026: ≈ 7 incidents (95% PI 2–13)"],
    size=16, rsize=16,
    note="Two goals: explanation (which factors matter, with honest uncertainty) and "
         "prediction (out-of-sample accuracy). They lead to two related but different models.")

# ---------------------------------------------------------------------------
# Section 1 - Data
# ---------------------------------------------------------------------------
divider("1   The data")

s = prs.slides.add_slide(prs.slide_layouts[L_TEXT_STAT])
ph(s, 1).text = "Data preparation"
for r in ph(s, 1).text_frame.paragraphs[0].runs:
    r.font.size = Pt(26)
fill(ph(s, 10).text_frame, [
    ("Source: ", "CCRB complaints against police officers – Incident Date and Incident Hour "
                 "(136,681 rows)"),
    ("Removed: ", "170 blank and 586 partial dates (e.g. 2013-__-__), and 207 records before 2000"),
    ("Daily series: ", "incidents counted per calendar day; days with none set to 0"),
    ("Reporting lag: ", "Sep–Oct 2026 dropped – complaints are still being filed "
                        "(Oct 2026: 3.6/day vs 8.2 in Oct 2025)"),
    ("Holidays: ", "17 NY public holidays and notable dates, marked on their actual date "
                   "(not the observed weekday)")], size=14, color=DARK)
for i, (num, lab) in enumerate([("9,740", "days modelled\n1 Jan 2000 – 31 Aug 2026"),
                                ("135,422", "incidents in the\nmodelling series"),
                                ("13.9", "mean incidents per day\n(median 13, max 81)")]):
    y0 = 1.05 + i * 1.65
    textbox(s, 8.4, y0, 4.4, 0.8, [num], size=40, color=BLUE, bullets=False)
    textbox(s, 8.4, y0 + 0.78, 4.4, 0.7, [lab], size=13, color=GREY, bullets=False)
notes(s, "Cleaning rules were set before modelling. The actual-date holiday rule came from "
         "a comparison in the analysis: effects follow the actual date, not the weekday off.")

content("Daily incident counts, 2000–2026",
        [("Noisy counts: ", "a typical day has 9–17 incidents; only 2 days have none"),
         ("Changing level: ", "about 11/day in 2000, about 20/day in 2006–09, about 8/day in 2026"),
         ("Spikes: ", "the highest day is 30 May 2020 (81 incidents)"),
         ("Count data: ", "small integers – a hint that Gaussian models will not fit well")],
        "fig2_incidents_per_day_scatter.png",
        cap="Each dot is one day (9,796 days, including the later-excluded Sep–Oct 2026).",
        note="The banding is because counts are integers. The level drifts and jumps, "
             "which matters for every model that follows.")

# ---------------------------------------------------------------------------
# Section 2 - Exploration
# ---------------------------------------------------------------------------
divider("2   Exploring the series")

content("Trend, level shifts and anomalies",
        [("Trend: ", "rises to about 20/day in 2005–09, then declines"),
         ("Level shifts: ", "binary segmentation of monthly means finds 9 change points; "
                            "sharpest Nov 2012 (−22%), Jul 2020 (−28%), Feb 2023 (+60%), "
                            "Aug 2025 (−40%)"),
         ("Anomalies: ", "robust z-score against the same weekday ±1–4 weeks; 22 days above "
                         "z = 4, including 7 days of the May–June 2020 protests")],
        "fig6_trend_shifts_anomalies.png",
        cap="(a) daily counts with 30- and 365-day means; (b) monthly level and change points; "
            "(c) anomaly scores.",
        note="Abrupt shifts often reflect changes in how complaints are received or recorded; "
             "the data cannot tell us the cause.")

content("Seasonality: a strong weekly cycle, a weaker yearly one",
        [("Weekly: ", "Wednesday 14% above the year's average day, Thursday and Friday about "
                      "10% above; Monday 22% below and Sunday 18% below"),
         ("Yearly: ", "May–June about 6–7% above average; November 7% below, "
                      "December 16% below"),
         ("Stable shape: ", "weekly boxes are narrow – the pattern holds every year")],
        "fig7_seasonality.png",
        cap="Indexes divide each day by its own year's mean, so trend is not mistaken for season.",
        note="Dividing by each year's mean is a simple way to separate seasonality from trend "
             "before formal decomposition.")

content("Holidays: family days are quiet, celebration days are busy",
        [("Baseline: ", "median of the same weekday 1–4 weeks either side (holidays excluded)"),
         ("Tests: ", "pooled % difference, bootstrap CI, Wilcoxon signed-rank test, "
                     "Benjamini–Hochberg q-values for 17 holidays"),
         ("Quieter: ", "Christmas −51%, Thanksgiving −50%, Christmas Eve −37%"),
         ("Busier: ", "Labor Day +69%, New Year's Day +59%, Independence Day +40%"),
         ("New Year's Day: ", "46% of its incidents occur 12–4 am – New Year's Eve after midnight")],
        "fig3_holiday_day_effect.png", text_w=5.0,
        note="Using the same weekday in nearby weeks controls for trend, season and weekday at "
             "once. Multiple testing correction matters with 17 holidays.")

content("Stationarity, ACF and PACF",
        [("As-is: ", "not stationary (KPSS p < 0.01); ACF 0.3–0.5 at all lags, peaks every 7 days"),
         ("Weekly difference: ", "stationary (ADF p < 0.001, KPSS p > 0.10); ACF spike −0.50 at "
                                 "lag 7 only, PACF decaying at 7, 14, 21, 28 → seasonal MA(1)"),
         ("Extra first difference: ", "over-differenced (lag-1 ACF −0.48)"),
         ("Suggests: ", "SARIMA(1,0,1)(0,1,1)₇; replacing holidays with expected values "
                        "changes nothing")],
        "fig9_acf_pacf.png", text_w=5.0,
        note="Classic Box-Jenkins identification. A single negative ACF spike at the seasonal lag "
             "with a decaying seasonal PACF is the signature of a seasonal MA(1).")

content("Decomposition: log-scale MSTL",
        [("Model: ", "log(y+1) = trend + weekly + yearly + remainder; robust MSTL, periods 7 and 365"),
         ("Strength (0–1): ", "trend 0.42, weekly 0.24, yearly 0.15"),
         ("Robust fit: ", "keeps the 2020 protest spike in the remainder instead of the seasonal terms"),
         ("Remainder: ", "variance close to the mean – mostly Poisson-like count noise")],
        "fig13_log_decomposition.png", text_w=4.6,
        note="MSTL extends STL to several seasonal periods. On the log scale the components "
             "multiply when converted back.")

content("Additive or multiplicative?",
        [("Seasonality is multiplicative: ", "the weekly swing tracks the level additively "
                                             "(r = 0.89) but much less as a percentage (r = 0.50)"),
         ("Noise is count-like: ", "additive remainder spread grows with the level, log remainder "
                                   "spread shrinks – variance rises with the mean"),
         ("Classical decomposition: ", "fixed seasonal indices and a moving-average trend that "
                                       "absorbs events – worst of the three"),
         ("Implication: ", "a count model with a log link")],
        "fig14_additive_vs_multiplicative.png", text_w=4.6,
        note="This is the bridge to the regression: multiplicative effects plus variance that "
             "grows with the mean is exactly what a log-link count GLM provides.")

# ---------------------------------------------------------------------------
# Section 3 - Explanation
# ---------------------------------------------------------------------------
divider("3   Explaining the counts")

content("Poisson vs negative binomial",
        [("Same mean model: ", "level, weekday, yearly Fourier, holidays, events; log link"),
         ("Overdispersion: ", "Poisson Pearson dispersion 1.30 vs 1.02 for NB (α = 0.020)"),
         ("Fit: ", "AIC 55,566 vs 55,227; likelihood-ratio test of α = 0: χ² = 341, p < 0.001"),
         ("Shape: ", "NB expects 776 days with 0–4 or 25+ incidents (observed 776; Poisson 622); "
                     "flat PIT histogram"),
         ("Consequence: ", "same point estimates, but Poisson standard errors are about 11% too small")],
        "fig17_count_model_fit.png", text_w=4.8,
        note="Rootogram, variance–mean plot and PIT histograms all point the same way: "
             "the negative binomial captures the extra-Poisson variation.")

s = title_only("Model E: the explanatory model")
picture(s, "fig23_model_E_equation.png", 5.25, 1.3, 7.58, 4.85)
textbox(s, 0.57, 1.45, 4.5, 4.7, [
    ("NB2 regression, ", "log link: Var = μ + αμ², estimated α = 0.0166"),
    ("Level: ", "9 change-point segments + cubic B-spline (knots ≈ every 11 months)"),
    ("Weekday: ", "Tue–Sun vs Monday, with a change from July 2020"),
    ("Yearly cycle: ", "3 Fourier pairs"),
    ("Calendar: ", "17 holidays + 4 around-holiday terms; 3 one-off events"),
    ("Size: ", "83 parameters, 9,740 days; HAC (Newey–West) standard errors")], size=14)
notes(s, "Each exp(coefficient) is a rate ratio – the multiplier on the expected count. "
         "The segment and spline coefficients only make sense together as the level curve.")

content("What drives the counts: rate ratios",
        [("Weekday vs Monday: ", "Wed 1.51 → 1.32 after Jul 2020; Sun 1.07 → 1.06"),
         ("Holidays: ", "Christmas 0.48, Thanksgiving 0.50, Christmas Eve 0.62, New Year's Eve 0.78; "
                        "Labor Day 1.59, New Year's Day 1.53, Independence Day 1.41, Halloween 1.20"),
         ("Around holidays: ", "day before Thanksgiving 0.71, 5 July 1.23, 26–30 Dec 0.86"),
         ("Yearly: ", "0.92 (mid-Dec) to 1.06 (early Jun)"),
         ("Events: ", "2020 protests ≈ 4.6×, 15 Feb 2003 ≈ 4.1×, 31 Aug 2004 ≈ 2.6×")],
        "fig18_count_model_effects.png", text_w=4.8,
        note="Figure from the segments-only fit (Step 12); model E's estimates differ by a median "
             "of 0.3%. Nine holidays have intervals that include 1.")

content("Level term: segments, spline, or both?",
        [("Problem: ", "fixed segments leave level drift → residual autocorrelation"),
         ("Spline alone: ", "better in-sample, but worse out-of-sample (MAE 3.42–3.43 vs 3.39) and "
                            "distorts the yearly cycle – it cannot follow abrupt shifts"),
         ("Segments + 12-month spline (E): ", "best BIC (−173), best CV MAE (3.38), Ljung–Box "
                                              "statistic 621 → 212, effects unchanged"),
         ("Overfitting check: ", "in-sample error at the noise floor; small out-of-sample gain")],
        "fig21_level_comparison.png", text_w=4.8,
        note="Blocked quarterly cross-validation with a 7-day buffer. The level segments were "
             "found from all data, so this tests the effects, not forecasting.")

content("How well does model E fit?",
        [("Point accuracy: ", "out-of-sample MAE 3.38 vs a noise floor of 3.34 – as good as "
                              "daily counts allow"),
         ("Intervals: ", "95% interval covers 95.3% of held-out days; 80% covers 82.8%"),
         ("Residuals: ", "mean 0, variance 1.0, Q–Q on the line; some short-run autocorrelation "
                         "remains (lag-1 ACF 0.09)"),
         ("Line vs data: ", "follows every level shift, the weekly cycle and the holidays")],
        "fig24_model_E_fit.png", text_w=4.6,
        note="The noise floor is the error we'd still have with the true expected counts, "
             "because counts are random. Matching it means the mean model is essentially right.")

two_col(
    "Explanation in plain language",
    [("Long-term level: ", "the biggest factor – about 12 a day in 2000–02, 20 in 2005–09, "
                           "12 in 2013–20, 9 in 2020–23, 14 in 2023–25 and 8 since August 2025"),
     ("Weekdays: ", "midweek busiest; Mondays and Sundays quietest; the gap has narrowed since 2020"),
     ("Holidays: ", "family holidays roughly halve the count; celebration days add 20–60%"),
     ("Season: ", "a mild cycle – spring and early summer slightly busier, December quieter"),
     ("Events: ", "large protests and the 2004 RNC stand out")],
    "What it means",
    ["These are patterns in complaints, not in all police activity",
     "Sudden level changes may reflect how complaints are made or recorded",
     "No location data – explanations like the Labor Day carnival are plausible, not proven",
     "Associations, not causes"],
    size=16, rsize=16,
    note="Plain-language reading of model E for a non-technical audience.")

# ---------------------------------------------------------------------------
# Section 4 - Prediction
# ---------------------------------------------------------------------------
divider("4   Predicting the counts")

content("Rolling-origin backtest of six models",
        [("Design: ", "every 28 days from Jan 2016 (139 origins): refit on past data only, "
                      "forecast 91 days; events unknown in advance"),
         ("Candidates: ", "seasonal naive (×2), ETS, SARIMAX (log), LightGBM, "
                          "NB multiplier (model E adapted)"),
         ("Winner – NB multiplier: ", "MAE 2.93 (1–7 days), 3.04 (8–28), 3.11 (29–91); "
                                      "next best SARIMAX 3.03 / 3.13 / 3.30"),
         ("Intervals: ", "NB 95% coverage 95.3–96.2%; SARIMAX 93.1–93.8%"),
         ("Noise floor 2016–26: ", "about 2.9 – one week ahead the NB model is at it")],
        "fig25_forecast_backtest.png", text_w=4.8,
        note="Model E itself can't forecast: its segments and spline use the whole series. "
             "The backtest forces every model to use only the past.")

s = title_only("The forecasting model: NB multiplier")
picture(s, "fig26_forecast_model_equation.png", 4.85, 1.35, 7.98, 4.75)
textbox(s, 0.57, 1.45, 4.1, 4.7, [
    ("Stage 1: ", "recency-weighted NB regression (half-life 3 years) gives calendar "
                  "multipliers m_t – weekday, yearly cycle, holidays"),
    ("Stage 2: ", "recent level L_T from the last 56 non-event days"),
    ("Forecast: ", "forecast = L_T × m_t, with negative binomial intervals"),
    ("Why it wins: ", "26 years to estimate rare holiday effects, but a level that updates quickly")],
    size=14)
notes(s, "Recency weighting replaces the hindsight-based July 2020 switch, so the weekday "
         "pattern can drift on its own.")

content("Forecast to 31 December 2026",
        [("Fitted on: ", "1 Jan 2000 – 31 Aug 2026"),
         ("Past forecasts: ", "the line in (a) shows 1–28-day-ahead backtest forecasts – "
                              "they track the data closely"),
         ("Next four months: ", "about 8.6 incidents a day; about 244 in December 2026"),
         ("Recorded Sep–Oct 2026: ", "far below the forecast because those complaints are "
                                     "still being filed")],
        "fig27_forecast_model_fit.png", text_w=4.4,
        note="Two interval bands in (b): the standard NB interval and a wider one that adds the "
             "level drift seen in the backtest at 61–91 days.")

s = prs.slides.add_slide(prs.slide_layouts[L_STAT])
ph(s, 1).text = "Thursday 31 December 2026: forecast"
for r in ph(s, 1).text_frame.paragraphs[0].runs:
    r.font.size = Pt(26)
drop_ph(s, 10)
for i, (num, lab) in enumerate([("6.9", "expected incidents"),
                                ("4 – 10", "80% prediction interval"),
                                ("2 – 13", "95% prediction interval"),
                                ("122", "days ahead of the last complete data")]):
    x0 = 0.75 + i * 3.1
    textbox(s, x0, 1.75, 2.9, 1.2, [num], size=48, color=BLUE, bullets=False,
            align=PP_ALIGN.CENTER)
    textbox(s, x0, 2.95, 2.9, 0.9, [lab], size=14, color=GREY, bullets=False,
            align=PP_ALIGN.CENTER)
textbox(s, 0.75, 4.1, 11.9, 1.1,
        [("Expected count = ", "recent level 7.59  ×  Thursday 1.34  ×  late December 0.91  ×  "
                               "New Year's Eve 0.75  =  6.9")],
        size=16, color=NAVY, bullets=False, align=PP_ALIGN.CENTER)
textbox(s, 0.75, 5.45, 11.9, 0.8,
        ["122 days is beyond the 91 days tested; allowing for level drift widens the 80% "
         "interval to 3–11 (95% stays 2–13)."], size=13, color=GREY, bullets=False)
notes(s, "A Thursday is busier than average, but New Year's Eve and the late-December lull "
         "pull the forecast down.")

two_col(
    "Prediction in plain language",
    ["The model learns from 26 years how much busier or quieter each weekday, time of year "
     "and holiday is – recent years count more",
     "It measures how busy the last eight weeks were, after allowing for the calendar",
     "Forecast = recent level × calendar effects",
     "Tested on ten years of forecasts using only past data, it beat five other models "
     "at every horizon from 1 day to 3 months"],
    "How much to trust it",
    ["A week ahead, its errors are as small as random variation allows",
     "Its 95% ranges contained 95–96% of actual days",
     "Further ahead, the overall level is the main uncertainty – it can shift suddenly",
     "For 31 Dec 2026: about 7 incidents, most likely between 4 and 10"],
    size=16, rsize=16,
    note="Plain-language reading of the forecasting model.")

two_col(
    "Limitations and next steps",
    [("Complaints ≠ incidents: ", "counts reflect willingness and ability to complain"),
     ("No location or detail: ", "causes cannot be tested"),
     ("Hindsight choices: ", "change points and events were found from the full data"),
     ("Reporting lag: ", "recent months are incomplete; the cut-off was set by inspection"),
     ("Remaining autocorrelation: ", "small short-run carry-over not modelled")],
    "Next steps",
    ["Add a short autoregressive term or a state-space level",
     "Model the reporting lag to use recent months (nowcasting)",
     "Add borough or complaint-type detail if available",
     "Re-check forecasts as December 2026 data arrive"],
    size=16, rsize=16,
    note="Limitations shape how far the conclusions can be pushed.")

s = prs.slides.add_slide(prs.slide_layouts[L_COVER_BLUE])
ph(s, 0).text = "Questions?"
ph(s, 1).text = "Jeff Riggs  ·  December 8, 2026"
notes(s, "Code, data and full write-up: CCRB_TimeSeries_Analysis_Code.docx and the "
         "step scripts in the ccrb_timeseries folder.")

# ---------------------------------------------------------------------------
# Talk track: replace each slide's notes with the full speaker script
# (presentation/talk_track.py, one entry per slide in order)
# ---------------------------------------------------------------------------
import runpy
TALK = runpy.run_path("presentation/talk_track.py")["TALK"]
assert len(TALK) == len(prs.slides), f"{len(TALK)} talk entries for {len(prs.slides)} slides"
for slide, text in zip(prs.slides, TALK):
    notes(slide, text.strip())

prs.save(OUT)
print(f"Saved {OUT} with {len(prs.slides)} slides")
