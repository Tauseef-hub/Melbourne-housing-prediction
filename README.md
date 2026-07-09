# Melbourne Housing Price Prediction

A Random Forest model that predicts Melbourne property prices from location and
property features — benchmarked honestly against a linear baseline, with
worst-case error reported next to the headline number.

![Model performance](visuals/model_performance.png)

## Results (reproducible, fixed seed)

| Metric | Random Forest | Linear baseline |
|---|---|---|
| Test R² | **0.799** | 0.493 |
| Mean absolute error | **$172,559** (~20% of the $870K median price) | $311,344 |
| RMSE | $292,523 | $464,858 |

The Random Forest explains ~80% of price variance — a **62% improvement in R²**
over the linear baseline.

## Data

- [Melbourne Housing Market (Kaggle)](https://www.kaggle.com/datasets/anthonypino/melbourne-housing-market), sales from 2016–2018.
- 34,857 raw listings → 27,247 with a sale price → **20,993** rows with complete
  location data, spanning 345 suburbs.

## Approach

1. **Clean** (`src/clean_data.py`) — drop rows without a price, keep 17 predictive columns.
2. **Engineer features** (`src/prepare_features.py`) — 22 features: property age,
   rooms-per-bathroom, distance-to-CBD bands, parking flag, one-hot property type,
   and missing-value flags.
3. **Train** (`src/train_model.py`) — 80/20 split (seed 42), 100-tree Random Forest
   (max depth 20), compared against Linear Regression on identical features.

## What drives price

Feature importance is dominated by **distance to CBD (26%)** and **postcode (20%)**,
then land size (10%), total rooms (9%), and bathrooms (8%). Location is king.

## Reproduce

```bash
pip install -r requirements.txt
python src/clean_data.py        # 34,857 -> 27,247 -> 20,993
python src/prepare_features.py  # 22 engineered features
python src/train_model.py       # R2 0.799, MAE $172,559
```

## Honest limitations

- Trained on 2016–2018 data — pre-COVID market dynamics.
- Under-predicts luxury homes (>$3M), where training data is thin.
- Postcode captures suburb reputation but not street-level variation.

## Stack

Python · pandas · scikit-learn · matplotlib

---

**Tauseef Mohammed Aoun** — Master of Data Science, Monash University
· [GitHub](https://github.com/Tauseef-hub) · [LinkedIn](https://www.linkedin.com/in/tauseef-aoun)
