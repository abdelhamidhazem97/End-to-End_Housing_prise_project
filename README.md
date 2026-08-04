# California Housing Price Prediction

End-to-end regression pipeline predicting median house values in California districts, served through a Streamlit interface.

Built on the classic California Housing dataset (1990 US census, ~20,640 districts). The point of this project is not the dataset — it is the pipeline: leak-free preprocessing, engineered features, a tuned gradient boosting model, and an interface that reuses the exact same transformation code at inference time.

## Results

| Model | RMSE | R² |
|---|---|---|
| Linear Regression (baseline) | _fill from notebook_ | _fill_ |
| Random Forest | _fill_ | _fill_ |
| **XGBoost (tuned)** | _fill_ | _fill_ |

Metrics reported on a held-out test set using a stratified split on median income.

## Feature engineering

Three ratio features carry most of the signal the raw columns miss:

- `rooms_per_household`
- `bedrooms_per_rooms`
- `population_per_household`

Raw room and bedroom counts scale with district size, so they say little on their own. The ratios describe housing density and quality, which is what correlates with price.

## Pipeline

Preprocessing is a single scikit-learn `ColumnTransformer`, fitted on the training split only and reused unchanged at inference.

```
numerical   -> SimpleImputer(median) -> StandardScaler
categorical -> SimpleImputer("missing") -> OneHotEncoder
```

Wrapping both branches in one fitted object is what prevents train/serve skew: the Streamlit app loads the same pickled transformer the notebook fitted, so a value entered in the form is treated identically to a training row.

## Model

XGBoost, chosen for tabular data with non-linear interactions between geography, density and price. Hyperparameters tuned with cross-validated randomised search; the final estimator is saved to `model_XGBoost.pkl`.

## Run it

```bash
git clone https://github.com/abdelhamidhazem97/california-housing-price-prediction.git
cd california-housing-price-prediction

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
```

Opens at `http://localhost:8501`.

## Stack

`Python` `scikit-learn` `XGBoost` `pandas` `NumPy` `Streamlit` `joblib`

## Limits

- Data is from the 1990 census. Predictions are a modelling exercise, not current market values.
- Median house value is capped at $500,001 in the source data, so the model systematically under-predicts at the top of the range.
- No spatial cross-validation. Nearby districts are correlated, so the held-out score is likely optimistic.

---

**Hazem Abdelhamed Elsendebisy** — [LinkedIn](https://www.linkedin.com/in/hazem-abdlhamid/) · [GitHub](https://github.com/abdelhamidhazem97)
