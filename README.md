# Day-Ahead Hourly Electricity Demand Forecast for a Steel Plant

[ภาษาไทย](README_th.md) | **English**

Notebooks: [`steel_energy_forecast_en.ipynb`](steel_energy_forecast_en.ipynb) (English) | [`steel_energy_forecast.ipynb`](steel_energy_forecast.ipynb) (Thai)

A portfolio project to practice time series forecasting, using steel plant data from UCI. The task is to forecast tomorrow's electricity use for all 24 hours, using data up to yesterday only.

**Summary:** On a 73-day test period, my baseline model (A) has a mean absolute error of 38.64 kWh per hour. That is about 18% better than the "same hour last week" method (47.09), but only about 1.3% better than a stronger benchmark (the average of the same hour on the same weekday over the previous 4 weeks, 39.16), which is very small. Adding holiday flags derived from `Load_Type` (model B) lowers the error to 31.72, a clear improvement, but that figure depends on an assumption described in section 5.

---

## 1. Problem

- Forecast `Usage_kWh` in kWh per hour (summed from 15-minute data).
- One day ahead: forecast all 24 hours of tomorrow in one go.
- A possible use is planning power purchases or tomorrow's production schedule. This framing is my own, not the plant's actual requirement.

## 2. Data

The data is the UCI Machine Learning Repository dataset *Steel Industry Energy Consumption* (DAEWOO Steel, Gwangyang, South Korea): https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption, licensed CC BY 4.0. I do not redistribute it; download it yourself.

The file has 35,040 rows and 13 columns, recorded every 15 minutes from 1 January to 31 December 2018, with no missing values.

I do not use `CO2(tCO2)` as a feature. Its correlation with `Usage_kWh` is 0.988 and it matches Usage × 0.0005 rounded to 2 decimals in 89% of rows, so it looks derived from the answer. I also exclude the reactive power and power factor columns because they are measured together with the consumption and are not known when forecasting ahead.

### A problem in the `date` column

The `date` column jumps backwards 365 times (every 96 rows). The timestamps are the end of each 15-minute interval, so a row labelled `0:00` is really the 23:45 to 24:00 interval of the previous day, but it carries the date of the day that just ended.

I fixed this by rebuilding timestamps from row order, starting at 00:15 in 15-minute steps, then shifting back by 15 minutes so each timestamp is the interval start.

I verified the fix with the file's own `Day_of_week` column: it matches the rebuilt timestamps in 35,040 of 35,040 rows. Without the 15-minute shift only 34,675 match, and the 365 mismatches are exactly the `0:00` rows. The `NSM` column (seconds since midnight) matches the timestamp labels in every row.

## 3. Method

1. Aggregate to hourly with `resample("1h").sum()`, giving 8,760 hours. I use the sum because kWh is energy accumulated over each interval, not a value to average.
2. Model A features: hour of day, day of week, weekend flag, the same hour 1, 2 and 7 days earlier, and the mean of the same hour over the previous 7 days. I use only values from at least 24 hours back; otherwise real use would need data that does not exist yet (leakage). The first 7 days lack full history and are dropped, leaving 8,592 rows.
3. Model B is A plus three holiday flags from `Load_Type` (`day_light`, `prev_day_light`, `next_day_light`: whether today, yesterday and tomorrow are holidays). A day counts as a holiday when more than 90% of the hours between 9:00 and 22:00 are Light Load. This finds 13 weekday holidays. See the assumption in section 5.
4. Split by time, not randomly, with `train_test_split(..., shuffle=False)`. A random split would let the model see hours next to test hours during training, which is impossible in real use.

   | Set | Period | Rows |
   |---|---|---|
   | Train | 8 Jan to 31 Aug | 5,664 |
   | Validation | 1 Sep to 19 Oct | 1,176 |
   | Test | 20 Oct to 31 Dec (73 days) | 1,752 |

5. `HistGradientBoostingRegressor`, tuned on validation only. I tried 18 settings (`max_leaf_nodes` 8, 15, 31 × `min_samples_leaf` 20, 50, 100 × `learning_rate` 0.03, 0.1, with `max_iter=200`) against the default. Tuning used model A features only and gave `max_leaf_nodes=15`, `min_samples_leaf=50`, `learning_rate=0.03`, applied to both A and B. I then retrained on train plus validation and looked at the test set.
6. A day-level bootstrap (resampling days with replacement, 1,000 rounds) to get confidence intervals for MAE, because hours within the same day are correlated.
7. Model A is saved with `joblib`; reloading it gives identical predictions (checked on the first 5 test hours: 15.53, 15.34, 15.34, 13.46, 13.37).

## 4. Results

I use three baselines with no ML: the same hour yesterday, the same hour last week, and the mean of the same hour on the same weekday over the previous 4 weeks (the "4-week baseline"). The third was added later, after I saw that the last-week baseline was weak, to make the comparison fairer.

### 4.1 Test results

| Method | Validation MAE | Test MAE (kWh/hour) | Improvement over last-week baseline (test) | Improvement over 4-week baseline (validation / test) |
|---|---|---|---|---|
| Baseline: yesterday | | 56.65 | | |
| Baseline: last week | | 47.09 | | |
| Baseline: 4 weeks | 41.28 | 39.16 | | |
| Model A (no Load_Type) | 37.82 | 38.64 | 18.0% | 8.4% / 1.3% |
| Model B (A plus holiday flags) | 30.39 | 31.72 | 32.6% | 26.4% / 19.0% |

A clearly beats the last-week baseline but beats the 4-week baseline by only 0.52 kWh on test. I can only conclude that A is slightly better than simple benchmarks; B is clearly better than all of them.

95% confidence intervals from a 73-day bootstrap:

| Item | Interval |
|---|---|
| MAE of A | 34.57 to 43.40 |
| MAE of B | 27.56 to 36.26 |
| MAE of last-week baseline | 40.54 to 53.30 |
| baseline minus A | +3.46 to +13.14 |
| baseline minus B | +9.51 to +21.41 |
| A minus B | +3.41 to +10.97 |

Every difference interval is entirely positive and does not cross zero. On this test period, the model beats the last-week baseline and B beats A, which is unlikely to be luck. I have not run a bootstrap against the 4-week baseline, so I do not claim A significantly beats it.

### 4.2 Tuning results (validation only)

| Setting | Train MAE | Validation MAE | Gap (validation minus train) |
|---|---|---|---|
| Default | 26.49 | 39.02 | 12.53 |
| Chosen (leaf=15, min_leaf=50, lr=0.03) | 35.29 | 37.82 | 2.53 |

The default overfits the training set (gap 12.53). The chosen setting has the lowest validation error and a gap of 2.53.

## 5. Limitations and assumptions

- Model B assumes `Load_Type` is a schedule known in advance, such as a holiday calendar or tariff schedule. The data leans that way but I cannot confirm it from the file alone. If `Load_Type` is computed from actual consumption, B's result is leakage. I therefore treat A as the main result and B as a result under an assumption.
- The holidays I use are inferred from the data (13 weekdays that are almost entirely Light Load), not checked against a real holiday calendar.
- I looked at test results several times while reporting, and the holiday-feature idea came after I saw A's errors on the year-end test period. I used validation to decide whether to keep the feature, and it gave the same conclusion, but B's test result is not as clean as A's.
- I have not broken down where B improves by day type. 31.72 is an all-days average; holiday features probably help only on holidays and weekends, so I do not claim an improvement on every day.
- A beats the 4-week baseline by only 1.3% on test, and another benchmark I tried (a fixed same-hour, same-weekday profile from the previous 8 weeks) gets a test MAE of 37.34, lower than A (its validation MAE of 39.96 still loses to A). So A's result does not clearly show that ML beats a well-designed benchmark.
- I added the 4-week baseline and the 8-week profile after seeing A's test result, which counts as another look at the test set. I did not tune the model on this result.
- This project forecasts one day ahead only. It does not support month- or year-ahead forecasts, and one year of data is not enough to learn yearly seasonality.
- The data covers a single year, so the model never sees a repeated season.
- Not production-ready. Before use, acceptable error would have to be agreed with operations, and the model tested against the plant's current method in shadow mode.

If I continued, I would analyse errors by day type and hour, use a real holiday calendar instead of inferring from `Load_Type`, add prediction intervals, and try multi-year data.

## 6. How to re-run

1. Download the data from the link in section 2 and place `Steel_industry_data.csv` in the same folder as the notebook (data and `model.joblib` are in `.gitignore`, not redistributed).
2. Install: `pip install pandas numpy scikit-learn matplotlib joblib`
3. Run `steel_energy_forecast.ipynb` from the first cell in order.
4. Only load a `model.joblib` file you created yourself, because loading can execute code, and use the same scikit-learn version as when it was saved.

## Data credit

Sathishkumar V E, Changsun Shin, Yongyun Cho (2021). *Steel Industry Energy Consumption* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52G8C. License CC BY 4.0.
