# Final Model Summary

**Project:** Predicting Used Car Prices in Pakistan (CS4048)  
**Deliverable:** Final model summary — what the model uses, how well it performs, and its main limitations.

## What the model is

The final model is a **Random Forest** regressor with 100 trees, `max_features=0.4`, and `min_samples_leaf=3`, trained on the raw asking price in PKR. It is wrapped in a scikit-learn pipeline:

- **Numeric features:** median imputation with missing-value indicators.
- **Categorical features:** missing values become an explicit `"Unknown"` category, then one-hot encoding (categories with fewer than 30 ads are grouped).
- **No scaling** is needed for a random forest.

The model was trained on **68,275 ads** and evaluated once on **17,069 held-out ads** from an 80/20 stratified split on price deciles.

## How well it performs

| Metric | Holdout value |
|---|---:|
| MAE | PKR 279,886 |
| RMSE | PKR 1,299,372 |
| R² | 0.893 |
| MAPE | 10.5% |
| Median absolute error | PKR 111,116 |

For context, the median baseline has MAE PKR 1,837,910, RMSE PKR 4,067,383, and R² -0.051. The forest therefore removes roughly 85% of the baseline's absolute error.

**Stability check:** 3-fold cross-validation on a 30,000-row stratified sample gives a mean RMSE of PKR 1,355,305 ± 101,397 (min PKR 1,254,773, max PKR 1,494,126). Hist Gradient Boosting is 0.7% lower on the same sample, which is small relative to the fold-to-fold spread; the holdout still favours Random Forest. The absolute CV error is higher because each fold trains on fewer rows.

## What it uses

The most important signals in the fitted forest are:

- engine size (cc) (0.239)
- cruise control (0.115)
- model year (0.081)
- car age (0.073)
- model (0.066)
- number of listed features (0.064)
- make (0.059)
- variant (0.050)
- body type (0.044)
- transmission (0.031)

In plain language: the model relies on the car's age/model year, engine size, make/model/variant, mileage, selected features (for example cruise control or navigation), and body style. These are **associations learned from ads**, not proof of causation. A sunroof may proxy for a higher trim level rather than create value by itself.

## Main limitations

1. **Asking prices, not sale prices.** Sellers may overprice, and the negotiated price is unobserved.
2. **Snapshot, not today.** The ads were refreshed between October 2020 and October 2022; inflation and import duties since then would shift the whole price level.
3. **Seller-entered data.** Mileage, model year, and condition can be inaccurate or optimistic, and the model cannot verify them.
4. **No photos, accident history, service records, or ownership count.** These often explain the gap between two otherwise identical cars.
5. **Expensive cars are under-predicted.** In the >80 lac band the average bias is PKR -1,048,918 and MAE is PKR 2,130,194. A few unique luxury listings dominate RMSE.
6. **Random split, not temporal.** A time-based split would better test generalisation to future listings.
7. **The headline R² is deliberately conservative.** Removing 3,193 duplicate listings lowered it from about 0.95 to 0.893; the lower number is the more honest estimate.

## Intended use

Use the model as a **starting estimate**, show a range rather than a single number, and let the seller or buyer adjust for condition, documentation, and urgency. The notebook exposes a reusable `predict_price()` function and saves the fitted pipeline, feature order, and reference date in `models/best_model.joblib`.
