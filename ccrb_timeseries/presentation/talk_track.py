"""
Speaker talk track for CCRB_TimeSeries_Presentation.pptx, one entry per
slide in order. Loaded by build_presentation.py into each slide's notes.
Written for an audience of college seniors studying statistics; about
1-2 minutes per content slide, ~25-35 minutes in total.
"""

TALK = [
# 1 Cover
"""Good afternoon. My name is Jeff Riggs, and today I'm going to walk you through a time-series analysis of complaints against New York City police officers.

The question in the title is simple: when do the incidents behind these complaints happen? The data come from New York City's Civilian Complaint Review Board, the CCRB, which investigates complaints from the public about police conduct. For each complaint we have the date of the incident, and we have 26 years of them, from 2000 to 2026.

Over the next half hour I'll take you through the full workflow you'd use on any count time series: cleaning the data, exploring it, decomposing it, building an explanatory model, and finally testing which model predicts best. Along the way you'll see some familiar tools, like ACF plots and decomposition, and some you may not have used as much, like negative binomial regression and rolling-origin backtesting.""",

# 2 Questions, data and approach
"""We had two questions, and it's worth separating them from the start, because they lead to different models.

The first is explanation: what drives day-to-day variation in complaint incidents? Here we care about effect sizes and honest uncertainty, things like how much busier a Wednesday is than a Monday.

The second is prediction: how well can we forecast future daily counts? Here the only thing that matters is out-of-sample accuracy.

The data are about 136,000 complaint incidents, aggregated to daily counts. The methods run from exploratory analysis and ACF/PACF through MSTL decomposition, Poisson and negative binomial regression, and a rolling-origin backtest. Everything was done in Python.

On the right are the headline results, so you know where we're going. Long-run level shifts are the biggest source of variation. There's a strong weekly cycle. Holidays matter a lot, in both directions. The counts are overdispersed, so a negative binomial beats Poisson. And our forecast for New Year's Eve 2026 is about seven incidents.""",

# 3 Divider: The data
"""Let's start with the data, because every modelling decision later depends on getting this part right.""",

# 4 Data preparation
"""The raw file has 136,681 rows, each with an incident date and an incident hour.

Some cleaning was needed. 170 rows had no date at all, and 586 had partial dates, like a year with underscores in place of the month and day. You can't place those on a daily time axis, so they were removed. We also dropped 207 records from before 2000, because the data before then are very sparse.

We then counted incidents per calendar day, filling days with no incidents as zero, so the series has no gaps. That's essential for any time-series method.

The most important decision is the reporting lag. Complaints are often filed weeks after the incident, so the most recent months are undercounted. October 2026 showed 3.6 incidents a day, against 8.2 the October before. So we cut the series at the end of August 2026.

That leaves 9,740 days and about 135,000 incidents, an average of 13.9 a day. Finally, holidays are marked on their actual dates; I'll come back to why.""",

# 5 Daily incident counts
"""Here's the raw daily series. Each dot is one day.

A few things jump out. First, these are small counts: a typical day has between 9 and 17 incidents, and the horizontal banding you see is simply because counts are whole numbers. That's an early hint that a model assuming continuous, normally distributed data won't be ideal.

Second, the level moves a lot. It's around 11 a day in 2000, climbs to about 20 a day around 2006 to 2009, then falls, and it's down to about 8 a day in 2026.

Third, there are spikes. The single highest day is 30 May 2020, with 81 incidents, during the protests that spring.

So we have a noisy count series with a moving level and some extreme days. Keep those three features in mind; each one shapes the modelling choices.""",

# 6 Divider: Exploring the series
"""Before fitting anything, we explore: trend, seasonality, holidays, autocorrelation, and decomposition.""",

# 7 Trend, level shifts and anomalies
"""This figure has three panels. The top one shows the daily data with a 30-day and a 365-day rolling mean. The 365-day mean is our trend estimate.

The middle panel is more interesting. I ran a binary segmentation on the monthly means, a change-point method that repeatedly splits the series where a split most reduces the squared error, with a penalty to avoid overfitting. It found nine change points. The sharpest are November 2012, down 22 percent; July 2020, down 28 percent; February 2023, up 60 percent; and August 2025, down 40 percent.

Notice that these are steps, not smooth trends. Changes that abrupt usually reflect something about how complaints are received or recorded, but the data alone can't tell us the cause.

The bottom panel flags anomalies. Each day is compared with the median of the same weekday one to four weeks either side, using a robust z-score. 22 days exceed z of 4, and seven of them are the late May to early June 2020 protests.""",

# 8 Seasonality
"""Now seasonality. A common mistake is to mix up trend and seasonality, so here every day is divided by its own year's average. A value of 1.1 means 10 percent above that year's typical day.

The weekly cycle is strong and very consistent. Wednesday runs about 14 percent above average, Thursday and Friday about 10 percent. Monday is 22 percent below and Sunday 18 percent below. And look how narrow the boxes are: that pattern holds year after year.

The yearly cycle is weaker. May and June are about 6 to 7 percent above average, while November is 7 percent below and December 16 percent below, partly because of the holidays.

The heatmap at the bottom shows every year and month, and you can see the level shifts again as changes in colour across years. The takeaway: any model will need a weekly component, and a smaller yearly one.""",

# 9 Holidays
"""Holidays deserve their own analysis. The design question is: what do you compare a holiday with? If you compare Christmas with the yearly average, you mix up the holiday effect with the trend, the season and the day of the week.

So each holiday is compared with the median of the same weekday one to four weeks either side. That one baseline controls for all three at once.

Then the statistics: a pooled percentage difference, bootstrap confidence intervals across years, a Wilcoxon signed-rank test, and, because we test 17 holidays at once, a Benjamini-Hochberg correction. That's the multiple-testing point your courses stress: with 17 tests, one or two would look significant by chance.

The results split cleanly. Family holidays are quiet: Christmas is down about half, Thanksgiving likewise, and Christmas Eve down 37 percent. Celebration days are busy: Labor Day up 69 percent, New Year's Day up 59 percent, and Independence Day up 40 percent.

One nice detail: 46 percent of New Year's Day incidents happen between midnight and 4 am. That's New Year's Eve celebrations being recorded on the next date.""",

# 10 Stationarity, ACF and PACF
"""Now classic Box-Jenkins identification. ACF and PACF plots are only interpretable on a stationary series, so we test that first, with two tests that have opposite null hypotheses. ADF's null is a unit root; KPSS's null is stationarity.

As-is, the series fails KPSS, and the ACF stays between 0.3 and 0.5 at every lag with peaks every seven days. That's a non-stationary series with weekly seasonality.

The weekly difference, today minus the same day last week, passes both tests. Look at its ACF: a single large spike of minus 0.5 at lag 7, and nothing at 14, 21 or 28. Its PACF, meanwhile, decays at 7, 14, 21 and 28. That combination is the textbook signature of a seasonal MA(1) term.

If we add an ordinary first difference on top, the lag-1 ACF becomes minus 0.48. That's the classic sign of over-differencing.

So the identification points to a SARIMA(1,0,1)(0,1,1) with period 7. I also re-ran this with holiday effects removed, and nothing changed.""",

# 11 Decomposition: log-scale MSTL
"""Next, decomposition. With two seasonal periods, weekly and yearly, the classical method isn't enough, so I used MSTL, which extends STL decomposition to several periods.

The fit is on the log scale, log of count plus one, so the components multiply when we convert back. That gives trend times weekly times yearly times remainder.

Two details matter. First, the robust option. Without it, the 2020 protest spike leaked into the yearly component and created a fake bump in late May in other years. Robust fitting down-weights extreme days, so they stay in the remainder where they belong.

Second, the strength measures, on a 0-to-1 scale: trend 0.42, weekly 0.24 and yearly 0.15.

And here's a useful diagnostic: the variance of the remainder is close to the mean count. That's what you'd expect if what's left is mostly Poisson-like random noise, which tells us the systematic structure has largely been captured.""",

# 12 Additive or multiplicative?
"""I ran the decomposition three ways, additive MSTL, multiplicative MSTL and classical multiplicative, to answer a question that sounds technical but drives the whole model choice: do the effects add or multiply?

Panel (c) answers it. If seasonality is multiplicative, the weekly swing measured in incidents should grow with the level, and measured as a percentage it should stay flat. The additive swing tracks the level closely, with a correlation of 0.89; the percentage swing much less, 0.50. So the effects behave like percentages.

Panel (d) looks at the noise. The additive remainder gets wider as the level rises; the log remainder gets narrower. Neither is flat. The truth is in between, and that's exactly how count data behave: the variance grows with the mean, but not in proportion to it.

The classical method did worst. It uses a fixed seasonal pattern and a moving-average trend that absorbs the 2020 spike.

So multiplicative effects plus count-type noise points to one model: a count regression with a log link.""",

# 13 Divider: Explaining the counts
"""That brings us to the explanatory model.""",

# 14 Poisson vs negative binomial
"""Both candidate models use the same mean structure with a log link: level, weekday, yearly Fourier terms, holidays and events. Under a log link every coefficient exponentiates to a rate ratio, a multiplier on the expected count.

The difference is the variance. Poisson assumes the variance equals the mean. The negative binomial adds a dispersion parameter, alpha, so the variance is mu plus alpha times mu squared.

The evidence is one-sided. The Poisson Pearson dispersion is 1.30, against the 1.0 it assumes; the negative binomial brings it to 1.02. AIC drops by about 340. The likelihood-ratio test of alpha equals zero gives a chi-square of 341. Note it's a boundary test, since alpha can't be negative, so the p-value is halved; either way it's tiny.

The rootogram and PIT histograms show it visually. Poisson expects too few very quiet and very busy days, so its PIT histogram is U-shaped. The negative binomial's is flat.

An important subtlety: the point estimates are nearly identical. Poisson's problem is that its standard errors are about 11 percent too small, so its confidence intervals would be too narrow.""",

# 15 Model E
"""This is model E, the final explanatory model, written out formally. Each day's count is negative binomial, with the log of its mean built from five parts.

The level uses nine change-point segments plus a cubic B-spline with knots about every 11 months. I'll explain on a later slide why it needs both.

Weekday terms compare each day with Monday, plus interaction terms that let the weekly pattern change from July 2020, because we saw it weaken.

The yearly cycle uses three pairs of sine and cosine Fourier terms, which give a smooth annual curve with few parameters. Calendar terms cover 17 holidays and 4 around-holiday days, and there are three one-off events.

That's 83 parameters estimated from 9,740 days, so about 117 days per parameter. The estimated alpha is 0.0166.

One technical point: the residuals show some day-to-day autocorrelation, which makes ordinary standard errors too small. So the confidence intervals use HAC, or Newey-West, standard errors with a 7-day window.""",

# 16 What drives the counts: rate ratios
"""Here are the estimates as rate ratios on a log scale. A rate ratio of 1 means no effect; blue intervals exclude 1.

Weekdays: before July 2020, Wednesday has a rate ratio of 1.51 against Monday, meaning 51 percent more incidents. Since then it's 1.32: the weekly pattern has flattened, and a joint Wald test says the change is real.

Holidays, holding everything else constant: Christmas 0.48 and Thanksgiving 0.50, so roughly half. Christmas Eve 0.62, New Year's Eve 0.78. On the other side, Labor Day 1.59, New Year's Day 1.53, Independence Day 1.41, and Halloween 1.20. Nine holidays, including Memorial Day and Veterans Day, have intervals that include 1.

The around-holiday terms show the effect spreads: the day before Thanksgiving is 0.71, and 5 July is 1.23.

The yearly cycle is mild, from 0.92 in mid-December to 1.06 in early June. And the events are large: the 2020 protest days ran at about 4.6 times the expected count.""",

# 17 Level term: segments, spline, or both?
"""This slide is about model selection, and it has a nice lesson.

After the first model, the residuals still had autocorrelation, mostly because the level drifts inside the fixed segments. The natural idea was to replace the segments with a flexible spline.

It didn't work. A spline alone fits better in-sample, but out-of-sample, using blocked quarterly cross-validation, the error got worse: 3.42 to 3.43 against 3.39. The reason is in panel (a): a smooth curve can't follow an abrupt step, so it misses on both sides of every shift. Flexible splines also began absorbing the yearly cycle.

The answer was to keep both: the segments handle the jumps, and a 12-month spline handles the drift between them. That's model E. It has the best BIC, 173 points lower, the best cross-validated error, and it cut the Ljung-Box autocorrelation statistic from 621 to 212, without changing the effect estimates.

I also checked for overfitting. In-sample error sits right at the noise floor rather than below it, so it isn't fitting noise. But most of its in-sample gain doesn't carry over out of sample. So don't over-interpret the fine wiggles in its level curve.""",

# 18 How well does model E fit?
"""How good is the fit? There's a concept here I find really useful: the noise floor. Even if we knew the true expected count every day, the observed counts would still vary randomly. Simulating from the fitted distribution, that alone gives a mean absolute error of about 3.34.

Model E's out-of-sample error is 3.38. So its expected counts are essentially as accurate as daily count data allow. The remaining error is mostly irreducible randomness.

The prediction intervals are well calibrated: the 95 percent interval contains 95.3 percent of held-out days, and the 80 percent interval contains about 83 percent.

The residuals look healthy: mean zero, variance one, and the quantile residuals sit on the Q-Q line. There's still a little short-run autocorrelation, about 0.09 at lag 1, which is why we used HAC standard errors.

And the plot shows the fitted line over the raw data. It follows the level shifts, the weekly rhythm and the holiday spikes.""",

# 19 Explanation in plain language
"""Let me step back and say what all of that means without the statistics.

The biggest factor is the long-term level. It's moved from about 12 incidents a day in 2000 to 20 in the late 2000s, and down to about 8 since August 2025.

Within any period, midweek is busiest and Mondays and Sundays are quietest, though that gap has narrowed since 2020. Family holidays roughly halve the count, while celebration days add 20 to 60 percent. There's a mild season, a bit busier in spring and early summer and quieter in December. And a handful of events, like large protests, stand out.

On the right are the caveats I'd want any reader to hold onto. These are patterns in complaints, not in all police activity: a busier day could mean more police contact, more willingness to complain, or both. Sudden level changes may reflect how complaints are made or recorded. We have no location data, so explanations like the Labor Day carnival in Brooklyn are plausible, not proven. And this is association, not causation.""",

# 20 Divider: Predicting the counts
"""Now the second question: prediction. Here the rules change.""",

# 21 Rolling-origin backtest
"""For prediction, the only fair test is to forecast as if you were really in the past. Model E can't be used directly, because its segments and spline were estimated from the whole series, including the future.

So I ran a rolling-origin backtest. Every 28 days from January 2016, 139 times in all, each model was refitted using only data before that date, and forecast the next 91 days. Holidays are on the calendar, so models can use them. One-off events aren't known in advance, so they're switched off in forecasts.

Six candidates: two seasonal naive benchmarks, ETS (Holt-Winters), a SARIMAX on log counts using the orders we identified earlier, LightGBM as the machine-learning option, and the NB multiplier, which is model E adapted for forecasting.

The NB multiplier won at every horizon. Its mean absolute error is 2.93 at one to seven days ahead, against 3.03 for SARIMAX, and 3.11 at one to three months, against 3.30. Its 95 percent intervals covered 95 to 96 percent of days, while SARIMAX's covered about 93.

The noise floor for this period is about 2.9, so a week ahead it's essentially as accurate as possible.""",

# 22 The forecasting model
"""Here's how the winning model works. It has two stages.

Stage one estimates calendar multipliers. It's the same negative binomial regression as model E, with weekday, yearly and holiday terms, fitted on all past data. Observations are weighted by recency, with weights that halve every three years. That lets the weekday pattern drift on its own, instead of relying on the July 2020 switch, which we only identified with hindsight.

Stage two estimates the current level, L_T: the total count over the last 56 non-event days, divided by the total of their calendar multipliers. You can think of it as how busy a regular Monday has been lately.

The forecast is simply that level times the calendar multiplier for the target day, with negative binomial prediction intervals around it.

Why does it beat SARIMAX and LightGBM? It combines two things they don't. Holiday effects are rare, a few days a year, so you need decades of data to estimate them well, but the level shifts suddenly, so you need it to update quickly. This model uses 26 years for the first and eight weeks for the second.""",

# 23 Forecast to 31 December 2026
"""Here's the model applied for real. It's fitted on all complete data, through 31 August 2026, and forecasts every day to 31 December.

In the top panel, the dark line through 2016 to 2026 is the model's own backtest forecasts, each made one to 28 days in advance. You can see it tracks the data closely, including through the level shifts.

The bottom panel zooms in on the forecast period, with 80 and 95 percent intervals. You can see the weekly rhythm, a bump on Labor Day, a deep dip on Thanksgiving, and the late-December lull. Over these four months it expects about 8.6 incidents a day, and about 244 in December.

Notice the orange circles for September and October. Those are counts recorded so far, and they're well below the forecast. That isn't a forecast failure: it's the reporting lag. Those complaints are still being filed, which is exactly why we excluded them from the fit.""",

# 24 Thursday 31 December 2026: forecast
"""So, the specific prediction: Thursday 31 December 2026.

The model expects 6.9 incidents. The calculation is transparent: the recent level of 7.59, times 1.34 because it's a Thursday, times 0.91 for the late-December low, times 0.75 because it's New Year's Eve. A Thursday on its own would push the count up, but New Year's Eve and the holiday season pull it down.

The 80 percent prediction interval is 4 to 10, and the 95 percent interval is 2 to 13.

One honest caveat: this is 122 days beyond the last complete data, and the backtest only tested up to 91 days. The bigger risk at long horizons isn't daily noise but the level shifting before the target date. When I add the level drift seen in the backtest, the 80 percent interval widens to 3 to 11, and the 95 percent interval stays 2 to 13.

And remember the New Year's Day effect: much of the New Year's Eve activity will be recorded on 1 January.""",

# 25 Prediction in plain language
"""In plain language, the forecasting model does two things.

First, it learns from 26 years of history how much busier or quieter each weekday, time of year and holiday is, with recent years counting more so the patterns can change.

Second, it measures how busy things have been over the last eight weeks, after allowing for the calendar. The forecast is that recent level multiplied by the day's calendar effects.

How much should we trust it? We tested it on ten years of forecasts made using only past data, and it beat five other models at every horizon from one day to three months. A week ahead, its errors are as small as random variation allows. And when it says it's 95 percent sure, it's right about 95 percent of the time.

The main uncertainty further ahead is the overall level, which has shifted suddenly several times. For New Year's Eve 2026, the answer is about seven incidents, most likely between four and ten.""",

# 26 Limitations and next steps
"""No analysis is complete without its limitations.

First, complaints aren't the same as incidents: the counts reflect people's willingness and ability to complain, not just what happened. Second, with no location or complaint detail, we can describe patterns but can't test causes. Third, some choices were made with hindsight: the change points and event days were found by looking at the full data, so the explanatory cross-validation is somewhat optimistic. Fourth, the reporting lag: the cut-off date was set by inspection rather than modelled. And fifth, there's still a small amount of short-run autocorrelation the models don't capture.

For next steps: add a short autoregressive term or a state-space level to capture that carry-over. Model the reporting lag directly, a technique called nowcasting, so we could use the most recent months instead of discarding them. Add borough or complaint-type detail if it becomes available. And, of course, check this forecast against what actually happens as the December data arrive.""",

# 27 Questions
"""Thank you. To summarise: the counts are driven mostly by a shifting long-term level, a strong weekly cycle and some large holiday effects. A negative binomial regression explains them well, and a two-stage version of it forecasts better than SARIMAX, ETS or machine learning.

All the code, data and a full written report are available, so every step can be reproduced.

I'm happy to take questions.""",
]
