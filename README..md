# Customer Churn Prediction – Production-Ready Pipeline

## Overview
This repository contains a **production-ready, time-aware machine learning pipeline** for predicting **monthly customer churn probabilities** using historical behavioral data.

The model is designed to generate **calibrated churn probabilities** (not just binary predictions) to support real business decisions such as customer retention and discount targeting.

---

## Problem Statement
Predict the probability that a customer will churn in a future month using only **historical information available at prediction time**, while avoiding data leakage and ensuring realistic evaluation.

---

## Data Assumptions
- Monthly aggregated customer behavior
- Each row represents one user in one month
- No explicit discount or offer exposure data
- Future behavioral features may be unavailable at prediction time

---

## Feature Engineering
All features are strictly derived from **past data only**.

### Features Used
- Lagged purchase behavior (`lag_1` to `lag_12`)
- Lagged behavioral metrics (visits, orders)
- Rolling statistics (mean and standard deviation)
- No use of `user_id` as a model feature (prevents leakage)

---

## Models
- Random Forest Classifier
- XGBoost Classifier

### Training Strategy
- Time-aware validation using `TimeSeriesSplit`
- Hyperparameter tuning with `RandomizedSearchCV`
- Optimization metric: **Log Loss**
- Probability calibration using `CalibratedClassifierCV`

---

## Model Performance

| Metric | Value |
|------|------|
| Baseline Log Loss | ~0.55 |
| Train Log Loss | ~0.49 |
| Validation Log Loss | ~0.53 |

The model consistently outperforms the baseline while maintaining stable train and validation performance.

---

## Forecasting
The pipeline supports **future churn prediction** by:
- Using only historical lag features
- Safely handling missing future behavioral data
- Generating churn probabilities for upcoming months

Predictions are exported to Excel for business use.

---

## Production Considerations
- No data leakage
- Time-aware evaluation
- Robust handling of missing future data
- Probabilistic outputs suitable for decision systems

---

## Output
- Churn probability per user per future month
- Excel file for downstream analytics and decision-making

---

## Future Improvements
- Threshold optimization based on business cost
- Customer segmentation (loyalty / price sensitivity)
- Integration with discount decision rules
- Model monitoring and retraining strategy

---

## Author
Ahmed
