import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "ai_job_dataset.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)

TARGET = "salary_in_usd"
CATEGORICAL_FEATURES = [
    "job_title",
    "experience_level",
    "employment_type",
    "company_location",
    "company_size",
    "employee_residence",
]
NUMERIC_FEATURES = [
    "work_year",
    "remote_ratio",
]

# Keep only columns present in the CSV
cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
num_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
feature_cols = cat_cols + num_cols

df_clean = df[feature_cols + [TARGET]].dropna(subset=[TARGET]).copy()

X = df_clean[feature_cols]
y = df_clean[TARGET]

# 2. Split BEFORE preprocessing to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Preprocessing pipelines
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ]
)

# 4. Define models to compare
models = {
    "Linear Regression": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    ),
    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=150,
                    max_depth=20,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    ),
}

# 5. Train & evaluate
metrics = {}
trained_models = {}

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    metrics[name] = {
        "r2": round(float(r2), 4),
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
    }
    trained_models[name] = pipeline
    print(f"{name} -> R2: {r2:.4f} | MAE: ${mae:,.2f} | RMSE: ${rmse:,.2f}")

# 6. Save models and UI dropdown metadata
joblib.dump(trained_models, os.path.join(MODELS_DIR, "salary_models.joblib"))

metadata = {
    "categorical_features": cat_cols,
    "numeric_features": num_cols,
    "feature_cols": feature_cols,
    "metrics": metrics,
    "dropdown_options": {
        col: sorted(df_clean[col].dropna().astype(str).unique().tolist())
        for col in cat_cols
    },
    "numeric_ranges": {
        col: {
            "min": float(df_clean[col].min()),
            "max": float(df_clean[col].max()),
            "median": float(df_clean[col].median()),
        }
        for col in num_cols
    },
}

with open(os.path.join(MODELS_DIR, "metadata.json"), "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved models and metadata to ./{MODELS_DIR}/")