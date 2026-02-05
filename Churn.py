import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer
from sklearn.impute import IterativeImputer
import matplotlib.pyplot as plt

df = pd.read_csv(r'c:\Users\Ahmed\Desktop\user_monthly_behavior_realistic.csv')
df = df.drop_duplicates()
df['month'] = pd.to_datetime(df['month'])
df = df.sort_values(["user_id", "month"]).reset_index(drop=True)

LAG_OPTIONS = [8, 10, 12]
ROLLING_OPTIONS = [3, 6, 9]


MODELS = {
    "randomforest": {
        "model": RandomForestClassifier(),
        "params": {
            "model__n_estimators" : [50, 100, 200, 500],
            "model__max_depth" : [None, 5, 10, 20],
            "model__min_samples_split" : [2, 5, 10, 20],
            "model__min_samples_leaf" : [1, 2, 5, 10],
            "model__max_features" : ['sqrt', 'log2', None, 0.3, 0.5],
            "model__n_jobs" : [-1, 1],
            "model__random_state" : [42]
        }
    },
    "xgb": {
        "model": XGBClassifier(
            random_state=42,
            objective="binary:logistic",
            eval_metric="logloss"
        ),
        "params": {
            'model__n_estimators': [20, 35, 50, 75, 100, 120, 135, 150],
            'model__max_depth': [2, 4, 6, 8, 10],
            'model__learning_rate': [0.03, 0.05, 0.1, 0.2],
            'model__subsample': [0.6, 0.8, 1.0],
            'model__colsample_bytree': [0.6, 0.8, 1.0]
        }
    }
}


numerical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy="median")),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

tscv = TimeSeriesSplit(n_splits=5)

results = []


for LAGS in LAG_OPTIONS:
    for ROLL in ROLLING_OPTIONS:

        temp_df = df.copy()

        for lag in range(1, LAGS + 1):
            temp_df[f"lag_{lag}"] = (
                temp_df.groupby("user_id")
                ["purchased"]
                .shift(lag)
            )

        lagged_features = [
                "number_of_visits",
                "total_number_of_orders"
            ]

        for col in lagged_features:
            temp_df[f"{col}_lag1"] = (
             temp_df.groupby("user_id")[col].shift(1)
        )
            
        temp_df['purchased_shifted'] = (
            temp_df.groupby("user_id")['purchased'].shift(1)
        )

        temp_df[f'rolling_mean_{ROLL}'] = (
            temp_df.groupby('user_id')
            ['purchased_shifted']
            .rolling(ROLL).mean()
            .reset_index(0, drop=True)
        )

        temp_df[f'rolling_std_{ROLL}'] = (
            temp_df.groupby('user_id')
            ['purchased_shifted']
            .rolling(ROLL).std()
            .reset_index(0, drop=True)
        )

        temp_df = temp_df.dropna().reset_index(drop=True)
        temp_df = temp_df.drop(columns=['purchased_shifted'])
        x = temp_df.drop(
            columns=['purchased', 'month', 'user_id']
        )
        y = temp_df['purchased']

        split_date = temp_df['month'].max() - pd.DateOffset(months=2)

        train_idx = temp_df['month'] <= split_date
        val_idx   = temp_df['month'] > split_date

        x_train = x[train_idx]
        x_val   = x[val_idx]
        y_train = y[train_idx]
        y_val   = y[val_idx]

        if len(y_val) <= 1:
            continue

        y_val_baseline = y_val.shift(1).iloc[1:]
        y_val_true = y_val.iloc[1:]

        if len(y_train) == 0 or len(y_val) == 0:
            continue

        baseline_rate = np.clip(y_train.mean(), 1e-5, 1 - 1e-5)

        baseline_proba = np.full(len(y_val), baseline_rate)

        baseline_logloss = log_loss(y_val, baseline_proba)



        num_features = (
            [f"lag_{i}" for i in range(1, LAGS + 1)]
                + [
                    f"rolling_mean_{ROLL}",
                    f"rolling_std_{ROLL}",
                    "number_of_visits_lag1",
                    "total_number_of_orders_lag1",
                    "number_of_products_viewed",
                    "number_of_products_added_to_cart",
                    "number_of_products_removed_from_cart"
                ]
        )


        preprocessor = ColumnTransformer(transformers=[
            ('num', numerical_pipeline, num_features),
        ])

        for model_name, model_info in MODELS.items():

            model_pipe = Pipeline([
                ("prep", preprocessor),
                ("model", model_info["model"])
            ])

            gridsearch = RandomizedSearchCV(
                        model_pipe,
                        param_distributions=model_info["params"],
                        n_iter=30,          # 🔥 السر هنا
                        cv=tscv,
                        scoring="neg_log_loss",
                        n_jobs=-1,
                        random_state=42
                    )

            gridsearch.fit(x_train, y_train)

            best_model = gridsearch.best_estimator_

            train_logloss = log_loss(
                y_train,
                best_model.predict_proba(x_train)[:, 1]
            )

            val_logloss = log_loss(
                y_val,
                best_model.predict_proba(x_val)[:, 1]
            )

            results.append({
                "model": model_name,
                "lags": LAGS,
                "rolling": ROLL,
                "baseline_logloss": baseline_logloss,
                "train_logloss": train_logloss,
                "val_logloss": val_logloss,
                "best_params": gridsearch.best_params_,
                "estimator": best_model,
                "features": x_train.columns.tolist()
            })


results_df = pd.DataFrame(results)
print(results_df.columns)

results_df["composite_score"] = (
    results_df["val_logloss"]
    + 0.5 * abs(results_df["val_logloss"] - results_df["train_logloss"])
    + 0.2 * (results_df["val_logloss"] / results_df["baseline_logloss"])
)

best_row = results_df.sort_values("composite_score").iloc[0]

best_model = best_row["estimator"]
BEST_LAGS = best_row["lags"]
BEST_ROLL = best_row["rolling"]


final_baseline_logloss = best_row["baseline_logloss"]
final_train_logloss = best_row["train_logloss"]
final_val_logloss = best_row["val_logloss"]

print("\nFINAL METRICS")
print("Baseline logloss     :", final_baseline_logloss)
print("Final Train logloss  :", final_train_logloss)
print("Final Val logloss    :", final_val_logloss)


# =======================
# ⭐⭐ التعديل الأول (حفظ الأعمدة)
# =======================
FEATURE_COLUMNS = best_row["features"]


# =======================
# FUTURE FORECAST
# =======================
future_predictions = []

for user in df['user_id'].unique():

    user_df = df[df['user_id'] == user]

    if len(user_df) < BEST_LAGS:
        continue

    hist = user_df.iloc[-BEST_LAGS:]
    lag_values = hist['purchased'].values.tolist()

    for step in range(1, 3):

        row = {
            f'lag_{i+1}': lag_values[i]
        for i in range(BEST_LAGS)
        }


# ======= Features غير متوفرة في المستقبل (إجباري)
        row["number_of_visits_lag1"] = np.nan
        row["total_number_of_orders_lag1"] = np.nan
        row["number_of_products_viewed"] = np.nan
        row["number_of_products_added_to_cart"] = np.nan
        row["number_of_products_removed_from_cart"] = np.nan

        # =======================
        # ⭐⭐ التعديل الثاني (rolling آمن)
        # =======================
        valid_lags = [v for v in lag_values[:BEST_ROLL] if not np.isnan(v)]

        row[f'rolling_mean_{BEST_ROLL}'] = row.get(
            f'rolling_mean_{BEST_ROLL}', np.nan
            )
        row[f'rolling_std_{BEST_ROLL}'] = row.get(
            f'rolling_std_{BEST_ROLL}', np.nan
            )

        input_df = pd.DataFrame([row])
        input_df = input_df.reindex(columns=FEATURE_COLUMNS)
        pred_proba = best_model.predict_proba(input_df)[0, 1]

        future_predictions.append({
            'user_id': user,
            'month_ahead': step,
            'prediction': pred_proba
        })

        lag_values = [pred_proba] + lag_values[:-1]


future_predictions_df = pd.DataFrame(future_predictions)

future_predictions_df.to_excel(
    'churn_prediciton.xlsx',
    index=False
)
