# Predicting Used Car Prices in Pakistan

**Course:** CS4048 – Data Science · **Dataset:** `pakwheels.csv` (89,956 ads, 17 columns) · **Task:** regression

## 1. Problem and data

PakWheels sellers write their own ads, so the data is messy: prices appear as "PKR 16.5 lacs" or "Call for price", mileage and engine size are text, and the same car can be re-listed under several URLs. The goal is to estimate a fair **asking price** from the information a seller provides.

After cleaning, **85,344** of the original **89,956** ads remain. The 80/20 stratified split gives **68,275** training rows and **17,069** test rows.

## 2. Cleaning decisions

| Stage | Rows removed | Rows remaining |
|---|---:|---:|
| Raw ads | — | 89,956 |
| Drop "Call for price" / missing target | 1,407 | 88,549 |
| Drop non-positive prices | 0 | 88,549 |
| Drop implausible prices (< PKR 1 lakh or > PKR 10 crore) | 12 | 88,537 |
| Drop duplicate listings (same title, year, mileage, price) | 3,193 | 85,344 |

Key fixes: 134 electric cars store battery size in **kWh**, not engine cc; these are separated. `assembly` is constant after normalising "Imported Cars" and "Imported", so it is dropped. Duplicate listings are removed to reduce train/test leakage. Missing categorical values become an explicit "Unknown" category.

## 3. What drives price

- Price is strongly right-skewed: a small number of luxury and imported cars sit far above the mass of hatchbacks and sedans. The log view is much closer to symmetric.
- `model_year` / `car_age` and `engine_cc` are the strongest numeric signals. Newer and larger-engine cars cost more, but the relationship is non-linear.
- Make, model, variant, and body type separate the market. SUVs, double cabs, and premium makes have much higher medians than hatchbacks.
- Mileage is negatively related to price but noisy; `km_per_year` helps distinguish a low-mileage old car from a heavily used one.
- Missingness is concentrated in `body_type` (about 9.5%), `car_features`, `color`, and `engine_type`. The pipeline keeps "Unknown" as a category rather than hiding it.

## 4. Models and results

Thirteen regressors were compared across linear, regularised, tree, bagging, boosting, instance-based, and neural families. SVM is excluded as required by the brief. Preprocessing (median imputation, scaling, one-hot encoding) is fitted inside every pipeline and every CV fold.

| Model | MAE (PKR) | RMSE (PKR) | R² | MAPE |
|---|---:|---:|---:|---:|
| Random Forest | 279,886 | 1,299,372 | 0.893 | 10.5% |
| Hist Gradient Boosting | 320,459 | 1,306,582 | 0.891 | 12.4% |
| Extra Trees | 300,702 | 1,445,948 | 0.867 | 10.9% |
| Decision Tree | 353,584 | 1,492,895 | 0.858 | 12.6% |
| Gradient Boosting | 596,663 | 1,612,898 | 0.835 | 27.7% |
| MLP Neural Network | 398,055 | 1,798,198 | 0.794 | 12.8% |

## 5. Best model and cross-validation

**Best model:** Random Forest. Holdout MAE **PKR 279,886**, RMSE **PKR 1,299,372**, R² **0.893**, MAPE **10.5%**.

3-fold cross-validation on a 30,000-row stratified sample of the training set gives a mean RMSE of **PKR 1,355,305 ± 101,397** for Random Forest. Hist Gradient Boosting is 0.7% lower on the same sample, which is small relative to the fold-to-fold spread. Each fold trains on two-thirds of that sample, so its error is naturally a little higher than the 80/20 holdout; the holdout remains the untouched test set and still selects Random Forest.

## 6. Error analysis

| Actual price band | Cars | MAE (PKR) | Median APE | Bias (PKR) |
|---|---:|---:|---:|---:|
| <10 lac | 3,606 | 105,619 | 10.3% | 57,971 |
| 10–20 lac | 4,532 | 149,545 | 6.5% | 50,343 |
| 20–40 lac | 5,596 | 200,017 | 4.4% | 15,493 |
| 40–80 lac | 2,553 | 365,715 | 3.8% | 16,195 |
| >80 lac | 782 | 2,130,194 | 5.6% | -1,048,918 |

A PKR 200,000 error is modest on a 3-crore Land Cruiser but very large on a 10-lakh Alto. The percentage-error column makes that difference visible. Positive bias means the model over-predicts the group; negative bias means it under-predicts.

## 7. Interpretation and limitations

The final model relies most on car age/year, engine size, make/model/variant, and selected feature flags. These are associations learned from ads, not proof of causation: a sunroof may proxy for a higher trim level rather than create value by itself.

**Limitations.** The target is the asking price, not the negotiated sale price. Seller-entered mileage and condition may be inaccurate. The ads are a 2020–2022 snapshot, so the model does not reflect today's inflation or import duties. Photos, accident history, service records, and ownership count are not available. The random split is not temporal, and a few ultra-expensive cars can dominate RMSE. The log-target comparison shows the trade-off between absolute and relative error.

**Recommendation.** Use the model as a starting estimate, show a range rather than a single number, and let the seller adjust for condition and documentation. With more time, add a time-based split, tune the forest and HistGB with a small grid, and calibrate prediction intervals.
