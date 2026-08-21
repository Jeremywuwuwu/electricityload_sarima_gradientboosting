# Electricity Load Forecasting: SARIMA vs Gradient Boosting vs Ensemble

## Overview
A 30-day-ahead time series forecasting project on daily electricity consumption, comparing a classical statistical model (SARIMA) against a machine learning approach (gradient boosting on engineered lag features), then averaging the two into a simple ensemble.

The ensemble wins on RMSE and MAE despite neither individual model dominating — a demonstration that averaging two forecasters with uncorrelated errors beats either alone.

## Dataset
UCI ElectricityLoadDiagrams20112014, a 15-minute-interval consumption dataset covering 370 clients.

This analysis uses a **single meter, MT_001**, resampled to daily totals.

| Property | Value |
|---|---|
| Frequency | Daily (aggregated from 15-minute readings) |
| Date range | 2012-01-01 to 2014-12-31 |
| Observations | 1,096 days |
| Missing days | 0 |

**Date range trimming.** The raw series reads zero for MT_001 until 2012-01-01, and 2015-01-01 contains only a single reading rather than a full day. Both were excluded so the series contains only complete, non-empty days.

![Daily electricity load](daily_load_series.png)

The series shows strong weekly cycling and clear annual seasonality, with pronounced troughs at year boundaries.

## Train/Test Split

The last **30 days** are held out as a single test set, defined with `TimeSeriesSplit`:

```python
splitter = TimeSeriesSplit(n_splits=5, test_size=30)
train_idx, test_idx = list(splitter.split(daily))[-1]
```

| Split | Range | Days |
|---|---|---|
| Train | 2012-01-01 → 2014-12-01 | 1,066 |
| Test | 2014-12-02 → 2014-12-31 | 30 |

`TimeSeriesSplit` always places the test fold *after* the training fold with no shuffling, so no future data leaks into training. This matters more in time series than in standard classification: a random split would let the model see December when predicting November.

## Model 1: SARIMA

`SARIMAX(order=(1,1,1), seasonal_order=(1,1,1,7))` — first-order differencing on both the non-seasonal and weekly components.

| Term | Coefficient | z | p |
|---|---|---|---|
| ar.L1 | −0.4745 | −6.655 | 0.000 |
| ma.L1 | +0.6352 | 9.959 | 0.000 |
| ar.S.L7 | +0.0721 | 3.289 | 0.001 |
| ma.S.L7 | **−1.0000** | −53.971 | 0.000 |
| sigma2 | 37,120 | — | 0.000 |

Every term is statistically significant:

1. **ar.L1** — yesterday's differenced load carries real information about today
2. **ma.L1** — the model corrects using the previous day's forecast error
3. **ar.S.L7** — the same weekday last week contributes signal
4. **ma.S.L7** — the error from 7 days ago carries strong negative weight

**The seasonal MA coefficient of exactly −1.0 is diagnostic of over-differencing.** A value pinned at the boundary means the seasonal differencing term is being cancelled out by the moving average, which happens when a stable weekly pattern gets differenced unnecessarily. `seasonal_order=(1,0,1,7)` — dropping seasonal differencing — would likely be the better specification.

![SARIMA forecast with confidence interval](sarima_forecast.png)

| Metric | Value |
|---|---|
| RMSE | 44.8 |
| MAE | 35.2 |
| MAPE | 20.5% |

## Model 2: Gradient Boosting on Lag Features

`HistGradientBoostingRegressor` trained on a supervised table built from the series itself. Since tree models have no notion of temporal ordering, time structure must be supplied explicitly as features.

**Feature set (11 total):**

| Group | Features |
|---|---|
| Lags | `lag1`, `lag2`, `lag7`, `lag14` |
| Rolling means | `roll7`, `roll14` |
| Calendar | `dow`, `month`, `is_weekend` |
| Cyclical encoding | `sin_doy`, `cos_doy` |

The sine/cosine day-of-year pair encodes annual seasonality continuously, so that December 31 and January 1 sit adjacent in feature space rather than at opposite extremes of a 1-to-365 integer.

```python
HistGradientBoostingRegressor(
    max_iter=500, learning_rate=0.05, max_depth=4,
    min_samples_leaf=20, random_state=0)
```

Trained on 1,052 rows (starting at day 14 so all lags and rolling windows are populated).

**Recursive forecasting.** With no future observations available, the model predicts one day, appends that prediction to history, rebuilds features, and rolls forward — repeating 30 times.

| Metric | Value |
|---|---|
| RMSE | 46.6 |
| MAE | 34.9 |
| MAPE | 22.0% |

### Feature Importance

![GBM permutation importance](gbm_feature_importance.png)

**`lag1` dominates overwhelmingly** at roughly 1.57, more than twenty times `lag2` at 0.07. Everything else is near zero, including all three calendar features (`dow`, `month`, `is_weekend`), which contribute essentially nothing.

This is worth dwelling on, because it interacts badly with recursive forecasting. The model leans almost entirely on yesterday's value — but from day 2 onward, "yesterday's value" is the model's own prior prediction. Errors compound rather than correct, which is the most likely explanation for gradient boosting posting the worst RMSE and MAPE of the three approaches.

The zero importance on calendar features does not mean weekday effects are absent. The lag and rolling features already encode them, leaving nothing additional for `dow` to explain.

## Model 3: Ensemble

A simple unweighted average of the two forecasts:

```python
ensemble_pred = (pred + gbm_pred) / 2
```

## Results

![Forecast comparison across all three models](forecast_comparison.png)

![Error metrics across all three models](metrics_comparison.png)

| Model | RMSE | MAE | MAPE% |
|---|---|---|---|
| SARIMA | 44.8 | 35.2 | **20.5** |
| Gradient Boosting | 46.6 | 34.9 | 22.0 |
| **Ensemble (avg)** | **43.1** | **33.6** | 20.6 |

**The ensemble wins on RMSE and MAE despite containing the worst individual model.** It beats SARIMA by 1.7 RMSE and gradient boosting by 3.5, while neither component model beats the other cleanly — SARIMA leads on RMSE and MAPE, gradient boosting leads marginally on MAE.

This is the classic ensemble result: when two models make errors that are not perfectly correlated, averaging cancels part of the independent error in each. SARIMA and gradient boosting approach the problem through entirely different mechanisms — one through differencing and autocorrelation, the other through recursive tree splits on lag features — so their mistakes are unlikely to coincide.

SARIMA retains the best MAPE by 0.1 points, a difference small enough to be noise.

## Conclusion

**The ensemble is the best forecaster**, reducing RMSE 3.8 percent below SARIMA and 7.5 percent below gradient boosting, at essentially no implementation cost.

**Gradient boosting underperformed as a standalone forecaster** but still contributed to the ensemble. Its 22.0 percent MAPE is the worst of the three, likely driven by the `lag1` dependency compounding across a 30-step recursive horizon. Its value here is diversification rather than accuracy.

**All three models carry roughly 20 percent MAPE**, which is high. Daily consumption for a single meter is volatile — the actual series in December swings between roughly 85 and 260 units — and a 30-day horizon with no exogenous inputs is a demanding task. These results should be read as a baseline rather than a production-grade forecast.

**The SARIMA specification is likely over-differenced.** The seasonal MA coefficient pinned at exactly −1.0 suggests `seasonal_order=(1,0,1,7)` would fit better, and that change alone might close part of the gap.

## Limitations

**Single meter, not aggregate load.** All results describe MT_001 in isolation. Individual meters are far noisier than aggregated regional demand, so these error rates are not representative of what the same methods would achieve on total system load.

**Recursive forecasting compounds error.** The gradient boosting model consumes its own predictions as inputs from day 2 onward. Given that `lag1` carries roughly 95 percent of total feature importance, small early errors propagate through the full horizon. Direct multi-step forecasting — training 30 separate models, one per horizon — would avoid this entirely.

**Feature importance computed on training data.** `permutation_importance` was run against `X_train` rather than a held-out set, so the ranking reflects what the model fit rather than what generalizes.

**No hyperparameter tuning.** SARIMA orders were chosen by inspection rather than a grid search over (p,d,q)(P,D,Q,s), and no ACF/PACF plots or stationarity tests appear in the notebook. The gradient boosting parameters were likewise fixed.

**Single test window.** All results come from one 30-day period in December 2014, which includes year-end holidays and may not be representative. Rolling-origin cross-validation across multiple 30-day windows would give a far more reliable comparison — and `TimeSeriesSplit(n_splits=5)` already generates five folds, only the last of which is used.

**Unweighted ensemble.** The two models are averaged 50/50 without optimization. Weighting by inverse validation error, or stacking with a meta-learner, would likely improve on a simple mean.

## Methods and Tools
Analysis performed in **Python** using `pandas`, `numpy`, `statsmodels`, `scikit-learn`, and `matplotlib`.

Techniques applied:
- Time series ingestion with European decimal formatting (`sep=';'`, `decimal=','`) and datetime index parsing
- Downsampling from 15-minute intervals to daily totals via `resample('D').sum()`
- Leakage-free temporal splitting with `TimeSeriesSplit`, preserving chronological order
- SARIMA modeling via `statsmodels.SARIMAX` with weekly seasonal terms and coefficient significance testing
- Forecast confidence intervals from `get_forecast().conf_int()`
- Supervised feature engineering from a univariate series: lag features, rolling means, calendar variables, and cyclical sine/cosine day-of-year encoding
- Histogram-based gradient boosting regression with `HistGradientBoostingRegressor`
- Recursive multi-step forecasting, appending predictions to history and rebuilding features each step
- Unweighted forecast averaging for ensembling
- Permutation-based feature importance via `sklearn.inspection.permutation_importance`
- Evaluation with RMSE, MAE, and MAPE across a 30-day horizon

## Repository Structure

| File | Contents |
|---|---|
| `timeseries_gradientboosting.ipynb` | Full pipeline: cleaning, SARIMA, gradient boosting, ensemble, and evaluation |
| `LD.txt` | Source data — UCI ElectricityLoadDiagrams20112014 |

Dataset available at: https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014

## Reference
UCI Machine Learning Repository — ElectricityLoadDiagrams20112014.
