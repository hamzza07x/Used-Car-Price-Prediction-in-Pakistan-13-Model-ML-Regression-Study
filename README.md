# Used Car Price Prediction in Pakistan

> An end-to-end machine-learning regression study on **89,956 PakWheels ads** — from "Call for price" and duplicate listings to a Random Forest that explains **89.3%** of the variation in unseen asking prices.

**CS4048 – Data Science · Regression mini-project · PakWheels dataset (2020–2022 snapshot)**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Holdout R2](https://img.shields.io/badge/Holdout_R%C2%B2-0.893-2E6FBB)
![Median error](https://img.shields.io/badge/Median_error-PKR_111%2C116-2A9D8F)
![Clean ads](https://img.shields.io/badge/Clean_ads-85%2C344-B07A16)

![Model comparison](figures/06_model_comparison.png)

*Holdout RMSE for the 13 models. Random Forest is lowest; the full methodology follows below.*

## At a glance

| Item | Value |
|---|---|
| **Task** | Regression — estimate a used car's asking price in PKR |
| **Dataset** | 89,956 PakWheels ads × 17 columns (2020–2022 snapshot) |
| **Clean dataset** | 85,344 ads; 63-column modelling table, 51 model features |
| **Model features** | 51 (41 numeric + 10 categorical) |
| **Models compared** | 13 regressors (SVM excluded as required by the brief) |
| **Best model** | Random Forest — 100 trees, `max_features=0.4`, `min_samples_leaf=3` |
| **Train / test** | 68,275 / 17,069 ads (stratified 80/20 on price deciles) |
| **Holdout R²** | **0.893** |
| **Holdout MAE** | **PKR 279,886** |
| **Median absolute error** | **PKR 111,116** |
| **MAPE** | **10.5%** |
| **3-fold CV RMSE** | **PKR 1,355,305 ± 101,397** |

> **One-line finding:** cleaning mattered more than model choice. Removing 3,193 duplicate listings dropped the apparent R² from about 0.95 to 0.893 — and made the estimate honest.

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Data cleaning](#data-cleaning)
- [Feature engineering](#feature-engineering)
- [Models trained](#models-trained)
- [Evaluation](#evaluation)
- [Results](#results)
- [Figures](#figures)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Using the saved model](#using-the-saved-model)
- [Reproducibility](#reproducibility)
- [Reports and deliverables](#reports-and-deliverables)
- [Limitations](#limitations)
- [Future work](#future-work)
- [Design decisions and viva questions](#design-decisions-and-viva-questions)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

PakWheels sellers write their own ads, so the data is messy in ways that are easy to miss:

- prices appear as `"PKR 16.5 lacs"`, `"1.2 crore"`, or `"Call for price"`;
- mileage and engine size are stored as text;
- electric cars put battery size in **kWh** inside the engine-capacity column;
- the same car can be re-listed under several URLs;
- one column (`assembly`) is constant after normalising its labels.

The goal is to predict the **asking price** from the information a seller provides — make, model, year, mileage, engine, transmission, location, features, and description — and to evaluate that prediction honestly.

This repository is the cleaned, reproducible version of the project. It fixes a cross-validation cell that used to run silently for 15+ minutes, repairs several data-quality problems in the original notebook, adds interpretation and error analysis, and includes a short report, a one-page model summary, and a methodology diagram.

**What makes it more than a `model.fit()` exercise:**

1. **Data cleaning is treated as part of modelling.** Each removal is counted and justified, and the effect on the score is reported.
2. **Thirteen models are compared under identical preprocessing**, so the leaderboard is fair.
3. **Evaluation goes beyond R².** It includes MAE, RMSE, MAPE, median absolute error, error by price band and make, bias, a log-target ablation, and two kinds of feature importance.
4. **The cross-validation is fast and transparent.** It prints a line after every fold and fits a fresh preprocessor inside each fold.

## Dataset

| Property | Value |
|---|---|
| Source | PakWheels used-car listings (`pakwheels.csv`) |
| Raw rows | 89,956 |
| Raw columns | 17 |
| Time span | 2020–2022 snapshot |
| Reference date | 2022-10-10 (the latest ad update in the data) |
| Target | `price` — asking price in PKR |
| Clean rows | 85,344 |
| Duplicate listings removed | 3,193 |
| Train rows | 68,275 |
| Test rows | 17,069 |

### Raw columns and how each one is treated

| Column | Type | Treatment |
|---|---|---|
| `Unnamed: 0` | integer index | Dropped |
| `ad_url` | string | Listing identifier; dropped from features |
| `title` | text | Parsed into `make`, `model`, `variant`; title length and word count |
| `location` | text | Split into `city` and `province`; `same_city` flag |
| `model_year` | numeric | Kept; used to build `car_age` |
| `price` | text | Parsed to PKR; target |
| `mileage` | text | Parsed to `mileage_km` |
| `engine_type` | categorical | Kept as a categorical feature |
| `transmission` | categorical | Kept as a categorical feature |
| `registered_in` | categorical | Kept; `is_unregistered` flag |
| `color` | categorical | Kept as a categorical feature |
| `assembly` | categorical | Normalised (`"Imported Cars"` → `"Imported"`), then dropped as constant |
| `engine_capacity` | text | Split into `engine_cc` and `battery_kwh`; `is_ev` flag |
| `body_type` | categorical | Kept; missing values become `"Unknown"` |
| `ad_last_updated` | date | `ad_age_days`; used to compute `car_age` at ad time |
| `car_features` | newline-separated text | `n_features` + 14 binary equipment flags |
| `description` | free text | Length, word count, 11 keyword flags + accident-free flag |

The final modelling table has **63 columns**. After dropping identifiers, the target, and columns that are not used as features, the model receives **51 columns**: 41 numeric and 10 categorical.

## Methodology

```mermaid
flowchart TD
    A["Raw PakWheels ads<br/>89,956 × 17"] --> B["Parse and repair<br/>price · mileage · year · dates · engine"]
    B --> C["Validity filters<br/>missing target · implausible prices"]
    C --> D["Deduplicate<br/>3,193 repeated listings"]
    D --> E["85,344 clean ads<br/>63-column modelling table"]
    E --> F["Feature engineering<br/>title · age · usage · equipment · location"]
    F --> G["Stratified 80/20 split<br/>on price deciles"]
    G --> H["Train<br/>68,275 ads"]
    G --> I["Holdout<br/>17,069 ads"]
    H --> J["13 models<br/>preprocessing inside each pipeline"]
    J --> K["Holdout evaluation<br/>MAE · MSE · RMSE · R² · MAPE · MedAE"]
    J --> L["3-fold CV<br/>30,000-row stratified sample"]
    K --> M["Random Forest selected"]
    L --> M
    M --> N["Error analysis · importance<br/>saved bundle · reports"]
```

A high-resolution version is below, with a printable PDF at [`report/Methodology_Diagram.pdf`](report/Methodology_Diagram.pdf).

<details>
<summary><strong>Open the full methodology diagram</strong></summary>

![Methodology diagram](figures/00_methodology_diagram.png)

</details>

**Leakage control.** Imputation, scaling, and one-hot encoding are fitted inside each scikit-learn pipeline. In cross-validation, every fold builds its own preprocessor from that fold's training rows only. The 17,069-row holdout is scored once, after model selection.

## Data cleaning

### Cleaning funnel

| Stage | Rows removed | Rows remaining |
|---|---:|---:|
| Raw ads | — | 89,956 |
| Drop `"Call for price"` / missing target | 1,407 | 88,549 |
| Drop non-positive prices | 0 | 88,549 |
| Drop implausible prices (< PKR 1 lakh or > PKR 10 crore) | 12 | 88,537 |
| Drop repeated listings (same title, year, mileage, price) | 3,193 | **85,344** |

The 1,407 missing targets are 1,405 literal `"Call for price"` entries plus 2 other unparseable values.

### Decisions and why they matter

| Decision | Why |
|---|---|
| Drop `"Call for price"` rows | There is no target to learn from. Imputing a price would invent the answer. |
| Drop prices below PKR 1 lakh or above PKR 10 crore | 12 entries look like data-entry errors or extreme outliers that would dominate RMSE. |
| Separate EV `kWh` from engine `cc` | 134 electric cars stored battery size in the engine column. Treating `330 kWh` as `330 cc` would put them at the bottom of the engine distribution. |
| Normalise and drop `assembly` | All 89,956 rows are `"Imported Cars"` or `"Imported"`. After mapping both to `"Imported"`, the column is constant and carries no information. |
| Drop 3,193 repeated listings | The same car re-listed under different URLs can appear in both train and test, inflating the score. This is the single biggest reason the honest R² is 0.893 rather than ~0.95. |
| Check exact duplicates and duplicate URLs | There are none (0 and 0), so the removal is specifically about repeated listings, not accidental row copies. |
| Keep missing categorical values as `"Unknown"` | Missingness itself can be informative (for example, a seller who did not list features). A most-frequent imputer would hide that signal. |

## Feature engineering

| Group | Features | Rationale |
|---|---|---|
| **Title** | `make`, `model`, `variant`, `title_length`, `title_word_count` | The title is the richest free-text field; parsing three levels captures more than the first word. |
| **Age** | `model_year`, `car_age`, `ad_age_days` | `car_age` is computed at the time of the ad, not relative to today, so old listings are not penalised. |
| **Usage** | `mileage_km`, `km_per_year` | A 10-year-old car with 40,000 km is not the same as a 3-year-old car with 40,000 km. |
| **Engine** | `engine_cc`, `battery_kwh`, `is_ev` | Separates combustion-engine size from EV battery capacity. |
| **Equipment** | `n_features`, `has_feature_list`, 14 flags (`abs`, `airbags`, `alloy_rims`, `navigation`, `cruise_control`, `sunroof`, `rear_camera`, `front_camera`, `keyless_entry`, `climate_control`, `heated_seats`, `rear_ac_vents`, `steering_switches`, `coolbox`) | Equipment is a proxy for trim level, which is not otherwise recorded. |
| **Description** | `description_length`, `description_word_count`, `has_description`, 11 keyword flags (`accident`, `genuine`, `original`, `urgent`, `first_owner`, `dealer`, `documents`, `transfer`, `bank`, `installment`, `flood`) + `desc_accident_free` | Seller language carries signal about condition, urgency, and ownership. This is deliberately simple, interpretable NLP — not a black-box embedding. |
| **Location** | `city`, `province`, `same_city` | Prices differ by city, and a car registered in the same city as the listing is easier to transfer. |
| **Registration** | `registered_in`, `is_unregistered` | Unregistered imported cars follow a different price logic. |

## Models trained

Thirteen regressors across the main scikit-learn families:

| Family | Models |
|---|---|
| Baseline | Dummy (median) |
| Linear | Linear Regression, Ridge, Lasso, Elastic Net |
| Tree | Decision Tree |
| Bagging | Random Forest, Extra Trees |
| Boosting | Gradient Boosting, Hist Gradient Boosting, AdaBoost |
| Instance-based | K-Nearest Neighbours |
| Neural network | Multi-layer Perceptron |

**SVM is excluded as required by the course brief.** The notebook covers the main regression families available in scikit-learn; there is no finite list of "every" algorithm.

**Practical notes**

- **KNN** is fitted on a random 12,000-row subset. Exact KNN on 68,000 rows with hundreds of one-hot columns is slow at prediction time; the cap is reported in the results.
- **MLP** is trained on `log1p(price)` because the raw-price MLP converged poorly. Predictions are transformed back to PKR before scoring, so all models are compared on the same scale.
- **No systematic hyperparameter search** was performed. The values are sensible defaults chosen before the comparison. The goal is a fair comparison and a reliable pipeline, not a leaderboard chase; tuning is listed under future work.

## Evaluation

### Metrics

| Metric | What it measures | Why it is included |
|---|---|---|
| **MAE** | Mean absolute error in PKR | Easy to explain to a non-technical audience |
| **MSE** | Mean squared error | Penalises large misses; used to derive RMSE |
| **RMSE** | Square root of MSE, in PKR | Same units as price, dominated by expensive cars |
| **R²** | Share of variance explained relative to predicting the mean | Scale-free summary of fit |
| **MAPE** | Mean absolute percentage error | Scale-free; useful for cheap cars, unstable near zero |
| **MedAE** | Median absolute error in PKR | Robust to a handful of luxury outliers |
| **Bias** | Mean(predicted − actual) | Sign shows systematic over- or under-prediction |

### Protocol

- **Split:** stratified 80/20 on price deciles, `random_state=42`. Both sets have the same median price (PKR 2,120,000).
- **Preprocessing:** median imputation with missing-value indicators for numeric columns; missing categories become `"Unknown"`; one-hot encoding with `min_frequency=30` groups rare levels. Scaling is applied only for scale-sensitive models (linear, KNN, MLP).
- **Holdout:** untouched until the final comparison. Model selection uses holdout RMSE.
- **Cross-validation:** 3 folds on a 30,000-row stratified sample of the training set, run for the two strongest and most different models (Random Forest and Hist Gradient Boosting). Each fold fits a fresh preprocessor and prints RMSE plus elapsed time.
- **Why CV uses a sample:** the original 5-fold CV on the full 68,000 rows with three heavy models was the 15+ minute silent cell. The sample keeps the check honest but fast; `CV_MAX_ROWS = None` restores full-data CV.

## Results

### Holdout performance — Random Forest

| Metric | Value |
|---|---:|
| MAE | **PKR 279,886** |
| MSE | 1.688 × 10¹² |
| RMSE | **PKR 1,299,372** |
| R² | **0.893** |
| MAPE | **10.5%** |
| Median absolute error | **PKR 111,116** |

For context, the median-price baseline has an MAE of **PKR 1,837,910**. The forest cuts that by **85%**, and its median error is about **10× smaller** than the baseline's (PKR 111,116 vs PKR 1,120,000).

### Full leaderboard (holdout, sorted by RMSE)

| Rank | Model | Target | MAE (PKR) | RMSE (PKR) | R² | MAPE | MedAE (PKR) | Train time |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Random Forest** | price | **279,886** | **1,299,372** | **0.893** | **10.5%** | **111,116** | 78.6 s |
| 2 | Hist Gradient Boosting | price | 320,459 | 1,306,582 | 0.891 | 12.4% | 142,372 | 39.7 s |
| 3 | Extra Trees | price | 300,702 | 1,445,948 | 0.867 | 10.9% | 111,453 | 54.7 s |
| 4 | Decision Tree | price | 353,584 | 1,492,895 | 0.858 | 12.6% | 133,636 | 10.0 s |
| 5 | Gradient Boosting | price | 596,663 | 1,612,898 | 0.835 | 27.7% | 308,973 | 22.1 s |
| 6 | MLP Neural Network | log1p(price) | 398,055 | 1,798,198 | 0.794 | 12.8% | 163,419 | 61.1 s |
| 7 | Linear Regression | price | 825,671 | 2,142,908 | 0.708 | 47.6% | 428,414 | 14.3 s |
| 8 | Lasso | price | 815,283 | 2,149,045 | 0.706 | 46.3% | 415,110 | 16.2 s |
| 9 | Ridge | price | 828,067 | 2,158,151 | 0.704 | 47.3% | 427,551 | 2.5 s |
| 10 | KNN | price | 672,967 | 2,204,695 | 0.691 | 24.3% | 271,352 | 9.2 s |
| 11 | AdaBoost | price | 1,334,610 | 2,494,458 | 0.605 | 90.9% | 1,069,608 | 23.3 s |
| 12 | Elastic Net | price | 908,423 | 2,550,942 | 0.586 | 46.8% | 448,062 | 14.3 s |
| 13 | Dummy Baseline | price | 1,837,910 | 4,067,383 | −0.051 | 89.9% | 1,120,000 | 1.7 s |

KNN uses 12,000 training rows; every other model uses 68,275.

**Reading the table:** Random Forest wins on every headline metric. Hist Gradient Boosting is close on RMSE and R² but has a higher MAE and MAPE. Extra Trees has a lower MAE than HistGB but a noticeably worse RMSE, which means it makes a few large mistakes on expensive cars. The linear models explain about 70% of the variance — respectable, but they cannot capture the non-linear age × model × engine interactions.

### Cross-validation

3 folds, 30,000-row stratified sample of the training set:

| Model | Folds | Rows per fold | Mean CV RMSE | Std | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| Hist Gradient Boosting | 3 | 30,000 | PKR 1,345,326 | 108,695 | 1,226,871 | 1,489,396 |
| Random Forest | 3 | 30,000 | PKR 1,355,305 | 101,397 | 1,254,773 | 1,494,126 |

Hist Gradient Boosting is **0.7% lower** on mean CV RMSE — smaller than the fold-to-fold spread of about PKR 100,000. The holdout still selects Random Forest, which wins all holdout metrics. This is a useful reminder that cross-validation estimates stability, while the holdout is the untouched test set used for the final choice.

Each fold trains on two-thirds of the 30,000-row sample (about 20,000 rows), so its RMSE is naturally higher than the 68,275-row holdout fit.

### Error by price band

| Actual price band | Cars | MAE (PKR) | Median APE | Bias (PKR) |
|---|---:|---:|---:|---:|
| < 10 lac | 3,606 | 105,619 | 10.3% | +57,971 |
| 10–20 lac | 4,532 | 149,545 | 6.5% | +50,343 |
| 20–40 lac | 5,596 | 200,017 | 4.4% | +15,493 |
| 40–80 lac | 2,553 | 365,715 | 3.8% | +16,195 |
| > 80 lac | 782 | 2,130,194 | 5.6% | **−1,048,918** |

Positive bias means over-prediction; negative means under-prediction. The model is slightly optimistic on cheap and mid-range cars and **under-predicts the most expensive cars by about PKR 1.05 million on average**. A PKR 200,000 error is large on a 10-lakh Alto (20%) but small on a 3-crore Land Cruiser (0.7%), which is why median APE is shown next to MAE.

### Error by make (selected)

| Make | Cars | MAE (PKR) | Median APE | Bias (PKR) |
|---|---:|---:|---:|---:|
| Mercedes Benz | 163 | 2,341,550 | 13.0% | −1,516,811 |
| MG | 122 | 797,554 | 4.3% | +445,874 |
| Nissan | 348 | 370,513 | 12.4% | +138,246 |
| Toyota | 5,521 | 343,966 | 5.5% | −8,148 |
| KIA | 471 | 227,047 | 3.3% | +70,986 |
| Honda | 3,242 | 198,246 | 5.1% | +11,964 |
| Suzuki | 5,196 | 99,788 | 5.7% | +5,894 |

Rare luxury makes are the hardest: Mercedes-Benz has an MAE of PKR 2.34 million and a large negative bias, while high-volume Suzuki is predicted within about PKR 100,000 on average. This is a data-density problem as much as a modelling problem.

### Target transformation ablation

The same Hist Gradient Boosting configuration trained on raw price and on `log1p(price)`:

| Target | MAE (PKR) | RMSE (PKR) | R² | MAPE |
|---|---:|---:|---:|---:|
| price | 320,459 | **1,306,582** | **0.891** | 12.4% |
| log1p(price) | **298,217** | 1,408,059 | 0.874 | **9.8%** |

The log target improves MAE and MAPE but worsens RMSE and R². It compresses the right tail, which helps typical cars and hurts the few very expensive ones. Neither target dominates; the choice depends on whether the cost of a large miss on a luxury car outweighs a small improvement for the average listing.

### What drives price

Top five features by impurity importance:

1. `engine_cc`
2. `feat_cruise_control`
3. `model_year`
4. `car_age`
5. `n_features`

Impurity importance favours continuous and high-cardinality features, so it is cross-checked with **permutation importance** on 3,000 holdout rows (3 repeats). The consistent story is that **age/year, engine size, model/trim, body type, and equipment level** carry most of the signal. These are associations learned from ads, not proof of causation: a sunroof may proxy for a higher trim rather than create value by itself.

## Figures

| Figure | Shows |
|---|---|
| [`01_price_distribution.png`](figures/01_price_distribution.png) | Price distribution on linear and log scales |
| [`02_missing_values.png`](figures/02_missing_values.png) | Missingness by column |
| [`03_correlation_heatmap.png`](figures/03_correlation_heatmap.png) | Correlations among numeric fields |
| [`04_price_by_year_and_make.png`](figures/04_price_by_year_and_make.png) | Price by model year and make |
| [`05_price_vs_mileage_and_body.png`](figures/05_price_vs_mileage_and_body.png) | Mileage vs price; price by body type |
| [`06_model_comparison.png`](figures/06_model_comparison.png) | Holdout RMSE and MAE for all models |
| [`07_actual_vs_predicted_and_residuals.png`](figures/07_actual_vs_predicted_and_residuals.png) | Actual vs predicted; residuals |
| [`08_error_by_price_band.png`](figures/08_error_by_price_band.png) | Error and bias by price band |
| [`09_error_by_make.png`](figures/09_error_by_make.png) | Error by make |
| [`10_cross_validation.png`](figures/10_cross_validation.png) | Fold-level CV RMSE |
| [`11_feature_importance.png`](figures/11_feature_importance.png) | Impurity-based importance |
| [`12_permutation_importance.png`](figures/12_permutation_importance.png) | Permutation importance on holdout rows |

### Model comparison

![Model comparison](figures/06_model_comparison.png)

### Actual vs predicted

![Actual vs predicted and residuals](figures/07_actual_vs_predicted_and_residuals.png)

### Error by price band

![Error by price band](figures/08_error_by_price_band.png)

### Feature importance

![Feature importance](figures/11_feature_importance.png)

## Repository structure

```text
.
├── Used_Car_Price_Regression_Project.ipynb           # clean notebook, no outputs
├── Used_Car_Price_Regression_Project_Executed.ipynb  # executed with all outputs
├── pakwheels.csv                                     # raw dataset (57 MB)
├── README.md
├── LINKEDIN_POST.txt                                 # post copy + GitHub metadata
├── requirements.txt
├── models/
│   └── best_model.joblib                             # fitted pipeline + metadata
├── results/
│   ├── cleaning_funnel.csv
│   ├── cv_results.csv
│   ├── error_by_make.csv
│   ├── error_by_price_band.csv
│   ├── metrics.json
│   ├── model_comparison.csv
│   └── target_ablation.csv
├── figures/
│   ├── 00_methodology_diagram.png
│   ├── 01_price_distribution.png
│   ├── ...
│   └── 12_permutation_importance.png
└── report/
    ├── DS_Project_Report.pdf                         # 2-page course report
    ├── DS_Project_Report.md
    ├── Final_Model_Summary.pdf                       # 1-page model summary
    ├── Final_Model_Summary.md
    └── Methodology_Diagram.pdf
```

## Quick start

### Option A — Google Colab (recommended)

1. Upload the folder to Google Drive, or upload the notebook and `pakwheels.csv` separately.
2. Open `Used_Car_Price_Regression_Project.ipynb` in Colab.
3. Choose **Runtime → Run all**.
4. If the CSV is not found, the notebook prompts you to upload it.
5. A full run takes roughly **10–20 minutes** on a standard CPU runtime. Progress is printed after every model and every CV fold, so the notebook never looks frozen.

For a faster demonstration, change these values near the top of the relevant sections:

```python
CV_FOLDS = 2
CV_MODELS_TO_RUN = 1
KNN_MAX_TRAIN = 5_000
```

Set `CV_MAX_ROWS = None` for full-data cross-validation.

### Option B — Local Jupyter

```bash
git clone <your-repo-url>
cd used-car-price-prediction-pakistan

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook Used_Car_Price_Regression_Project.ipynb
```

Keep `pakwheels.csv` in the same folder as the notebook.

> **GitHub note:** `pakwheels.csv` is 57 MB, above GitHub's 50 MB soft limit for normal files. Either use Git LFS, attach the CSV as a release asset, or add it to `.gitignore` and document where to download it. The notebook and all results are small.

## Using the saved model

The bundle contains the fitted pipeline, the exact feature order, the reference date, the holdout metrics, and the number of training rows:

```python
import joblib

bundle = joblib.load("models/best_model.joblib")

print(bundle["model_name"])        # Random Forest
print(bundle["trained_on_rows"])   # 68275
print(bundle["reference_date"])    # 2022-10-10
print(len(bundle["feature_columns"]))  # 51

model = bundle["model"]
metrics = bundle["metrics"]
```

The model expects the **51 engineered features**, not raw ad text. The cleanest way to go from a raw car description to a prediction is the notebook's `predict_price()` helper, which runs the same `engineer_features` and `build_features` steps used in training:

```python
# Run the notebook up to the predict_price() cell first.
predict_price(
    title="Honda Civic Oriel 2020",
    model_year=2020,
    mileage="50,000 km",
    engine_capacity="1500 cc",
    transmission="Automatic",
    body_type="Sedan",
    location="Karachi Sindh",
    registered_in="Karachi",
    car_features="Air Conditioning\nAir Bags\nABS\nAlloy Rims",
    description="First owner, no accident, all documents complete.",
)
```

For a production service, extract the feature-engineering helpers into a module, save the fitted preprocessor and model together (already done in the bundle), and validate that incoming columns match `feature_columns` before calling `predict`.

## Reproducibility

- **Seed:** `random_state=42` for the split, the models, and the permutation importance.
- **Split:** stratified on price deciles, so the holdout has the same price mix as training.
- **Preprocessing:** inside every pipeline and every CV fold; no fitting on the holdout.
- **Metrics:** computed on the original PKR scale, including the MLP (which is trained on `log1p(price)` and inverse-transformed).
- **Artefacts:** the executed notebook writes `results/*.csv`, `results/metrics.json`, all figures, and the model bundle. The report and summary are generated from those files, not typed by hand.
- **Tested with:** Python 3.12, pandas 2.2.3, scipy 1.13.1, scikit-learn 1.5.2. `requirements.txt` uses lower bounds so Colab can resolve its own versions.
- **Runtime:** about 2 minutes for the redesigned CV block on a laptop CPU; 10–20 minutes for the whole notebook on Colab.

## Reports and deliverables

| Deliverable | File | Notes |
|---|---|---|
| Notebook (clean) | [`Used_Car_Price_Regression_Project.ipynb`](Used_Car_Price_Regression_Project.ipynb) | 48 cells, no outputs, ready to run |
| Notebook (executed) | [`Used_Car_Price_Regression_Project_Executed.ipynb`](Used_Car_Price_Regression_Project_Executed.ipynb) | All outputs and charts |
| Short report (1–2 pages) | [`report/DS_Project_Report.pdf`](report/DS_Project_Report.pdf) | 2 pages: problem, cleaning, EDA, models, CV, errors |
| Final model summary | [`report/Final_Model_Summary.pdf`](report/Final_Model_Summary.pdf) | 1 page: inputs, performance, limitations |
| Methodology diagram | [`report/Methodology_Diagram.pdf`](report/Methodology_Diagram.pdf) | Printable vector version |
| Metrics | [`results/metrics.json`](results/metrics.json) | Machine-readable final results |
| Model bundle | [`models/best_model.joblib`](models/best_model.joblib) | Pipeline, feature order, reference date, metrics |

The report's structure:

1. Problem and data.
2. Cleaning decisions and their effect on the row count.
3. What drives price (EDA).
4. Model comparison and the best model.
5. Cross-validation stability.
6. Error analysis and limitations.

## Limitations

- **Asking price, not sale price.** The target is what the seller hopes to get, not what the buyer pays. Negotiated prices are not in the data.
- **Self-reported inputs.** Mileage, condition, and features are seller-entered and may be inaccurate or optimistic.
- **Time snapshot.** The ads are from 2020–2022. The model does not reflect today's inflation, taxes, or import duties.
- **Random split, not temporal.** A time-based split would be a harder and more realistic test of forward-looking performance.
- **Rare and luxury cars.** The >80 lac band is under-predicted by about PKR 1.05 million on average, and Mercedes-Benz has an MAE of PKR 2.34 million. A handful of unique cars can dominate RMSE.
- **Limited features.** No photos, accident history, service records, ownership count, or condition grade. These are likely the largest missing signals.
- **Simple text features.** Title and description are handled with lengths and keyword flags, not embeddings or a language model.
- **No prediction intervals.** A single point estimate hides uncertainty; quantile regression or conformal prediction would be better for a real product.

## Future work

1. **Tune the top two models** with a small randomized search (RF and HistGB), keeping the same holdout protocol.
2. **Add prediction intervals** with quantile regression or conformal prediction, and report a range instead of one number.
3. **Try a temporal split** to measure how quickly the model degrades as the market moves.
4. **Improve text modelling** with TF-IDF or a small sentence-embedding model on titles and descriptions.
5. **Add external signals** such as registration year, import duty, city-level demand, and fuel prices.
6. **Collect better condition data** — photos, accident history, service records, ownership count.
7. **Package the pipeline** as a small API or Streamlit app with input validation and a confidence range.

## Design decisions and viva questions

| Question | Short answer |
|---|---|
| Why is SVM excluded? | The course brief requires it. Kernel SVM on 68,000 rows with dozens of one-hot columns would also be slow and memory-heavy. |
| Why stratify the split? | Price is right-skewed. Stratifying on price deciles keeps the cheap/expensive mix representative and makes the holdout score more stable. |
| Why put preprocessing inside a pipeline? | To prevent leakage. Imputation, scaling, and one-hot encoding must be learned from training rows only, including inside each CV fold. |
| Why is CV RMSE higher than holdout RMSE? | Each CV fold trains on about 20,000 rows (two-thirds of the 30,000-row sample), while the holdout model trains on 68,275. Less data means more error. |
| Why does the log target improve MAE but worsen RMSE? | Log compression helps typical cars and percentage error, but it shrinks the predicted range, so the most expensive cars are under-predicted more. |
| Why choose Random Forest if HistGB has a slightly better CV mean? | The difference (0.7%) is smaller than the fold-to-fold spread. The untouched holdout is the selection set, and Random Forest wins every holdout metric. |
| What does R² = 0.893 mean? | The model explains 89.3% of the variance in holdout prices relative to a mean-price baseline. It is not 89.3% "accuracy". |
| Why report median absolute error? | MAE and RMSE are dominated by a few luxury cars. MedAE shows the typical error: about PKR 111,000. |
| Where does the model fail most? | Cars above 80 lac, where it under-predicts by about PKR 1.05 million on average, and rare luxury makes such as Mercedes-Benz. |
| Why remove duplicate listings? | The same car re-listed under different URLs can land in both train and test, which inflates the score. Removing them lowered R² from about 0.95 to 0.893 — the more honest number. |
| What is the single biggest lesson? | Cleaning and evaluation mattered more than model choice. The top two models are within 1% of each other; the data decisions changed the score by much more. |

## Acknowledgements

- Dataset: PakWheels used-car listings, supplied as part of the CS4048 Data Science regression project.
- Built with pandas, NumPy, scikit-learn, Matplotlib, and joblib.
- This project is not affiliated with PakWheels.

## License

Released for educational and portfolio use. The dataset remains the property of PakWheels; check its terms before redistributing the raw CSV. No warranty is provided for predictions used in real transactions.
