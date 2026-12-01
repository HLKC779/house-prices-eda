# Predict House Prices: Data & EDA

A beginner-friendly, reproducible project using Kaggle's **House Prices:
Advanced Regression Techniques** competition and the Ames, Iowa housing data.
It walks through the full workflow, with extra attention to inspecting data and
avoiding leakage.

> **Dataset caveat:** Kaggle states that the houses and prices are generated
> for this practice competition; they are not real-estate facts. The workflow
> and the results produced by running it are real, but should not be used to
> value actual homes.

## The question and measurement

- **User:** An agent who wants a fair estimate before listing a house.
- **Target:** `SalePrice`, in dollars; this is a regression problem.
- **Inputs:** Property facts available when the listing is prepared.
- **Primary score:** RMSLE, matching the competition's log-price objective.
- **Also report:** RMSE and MAE in dollars, for an interpretable error scale.
- **Baselines:** Predict the development-set median for every house, and fit
  a one-feature model using `OverallQual`.

The holdout split is made immediately after loading and is kept out of EDA,
preprocessing, cross-validation, and tuning. Cross-validation and tuning use
only the development partition.

## Data and leakage

The competition training file has 1,460 labeled houses and 79 descriptive
fields (plus the target and identifier). Some values are missing by design;
the EDA shows missingness before any imputation.

The project drops `Id`, `MoSold`, `YrSold`, `SaleType`, and `SaleCondition`
before modeling. The ID is not a property characteristic; the other fields
describe the transaction or timing, which is not guaranteed at listing time.
`SalePrice` is the target and is never an input. Imputers and encoders are
inside a scikit-learn pipeline, so cross-validation learns them from each
training fold only.

## Get the data

1. Sign in to Kaggle and accept the competition rules on the [competition
   page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
2. Download `train.csv` and place it at `data/raw/train.csv`.
3. Optionally place `test.csv` alongside it. The project does not use this
   unlabeled competition test set for validation or reporting.

The dataset is not redistributed here. The first notebook cell checks the
expected path and gives an actionable error if `train.csv` is absent.

## Run the project

Use Python 3.10 or newer.

```bash
cd house-prices-eda
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
jupyter notebook notebooks/house_prices_eda.ipynb
```

Run notebook cells from top to bottom. It will save charts in `reports/`,
write the tuned pipeline to `models/house_price_model.joblib`, and produce a
metrics summary and holdout error table in `reports/`. Generated files and
local data are ignored by Git.

## Project sequence

1. State the question, target, intended use, available-at-listing inputs, and
   evaluation measures.
2. Inspect rows, columns, types, missing values, duplicates, distributions,
   outliers, and relationships. Treat unusual records as things to investigate,
   not automatic deletion candidates.
3. Establish median-price and `OverallQual`-only baselines.
4. Compare a regularized linear model and a random forest with preprocessing
   and cross-validation.
5. Tune the cross-validation winner using development data only, then evaluate
   once on the untouched final holdout.
6. Review permutation importance and large holdout errors without using those
   results to retune.
7. Save the fitted pipeline, metrics, predictions, and a concise generated
   report.

## Limits

The random split estimates performance on a similar sample from this
competition, not on future sales or another city. The competition's target
population and synthetic prices limit real-world conclusions. A trained model
is a learning artifact, not a professional appraisal.
