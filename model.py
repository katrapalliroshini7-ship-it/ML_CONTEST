import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


def clean_gridvolt(X):
    X = X.copy()
    X.columns = X.columns.astype(str).str.strip()

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype(str).str.strip()

            X[col] = X[col].replace(
                ["NA", "N/A", "null", "None", "--", "unknown",
                 "error", "corrupt_sensor", "ERR_READ", ""],
                np.nan
            )

            s = (X[col].astype("string")
                 .str.replace(",", ".", regex=False)
                 .str.replace(r"(?i)\s*mw\s*$", "", regex=True)
                 .str.strip())

            numeric = pd.to_numeric(s, errors="coerce")

            if numeric.notna().mean() >= 0.80:
                X[col] = numeric
            else:
                X[col] = X[col].astype("string").str.lower()

    for col in X.select_dtypes(include=np.number):
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

    return X


def train_gridvolt(X_train, y_train):
    X = clean_gridvolt(X_train)

    y = pd.to_numeric(
        pd.Series(y_train).astype(str)
        .str.replace(",", ".", regex=False)
        .str.replace(r"(?i)\s*mw\s*$", "", regex=True),
        errors="coerce"
    )

    valid = y.notna() & np.isfinite(y)

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X, y)

    return {"model": model, "columns": X.columns.tolist()}


def predict_gridvolt(model, X_test):
    X = clean_gridvolt(X_test)

    for col in model["columns"]:
        if col not in X.columns:
            X[col] = np.nan

    X = X[model["columns"]]

    return model["model"].predict(X).astype(float)


def clean_payshield(X):
    X = X.copy()
    X.columns = X.columns.astype(str).str.strip()

    X = X.drop(columns=["txn_id"], errors="ignore")

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype(str).str.strip()

            X[col] = X[col].replace(
                ["NA", "N/A", "null", "None", "--", "unknown", ""],
                np.nan
            )

            if col == "is_cross_border":
                X[col] = X[col].str.lower().map({
                    "yes": 1, "true": 1, "1": 1, "1.0": 1,
                    "no": 0, "false": 0, "0": 0, "0.0": 0
                })
                continue

            s = (X[col].astype("string")
                 .str.replace(",", ".", regex=False)
                 .str.replace(r"[$£€]", "", regex=True)
                 .str.strip())

            numeric = pd.to_numeric(s, errors="coerce")

            if numeric.notna().mean() >= 0.80:
                X[col] = numeric
            else:
                X[col] = X[col].astype("string").str.lower()

    for col in X.select_dtypes(include=np.number):
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

    return X


def train_payshield(X_train, y_train):
    X = clean_payshield(X_train)

    y = pd.to_numeric(
        pd.Series(y_train).astype(str).str.strip(),
        errors="coerce"
    )

    valid = y.isin([0, 1])

    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].astype(int).reset_index(drop=True)

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    def build_model():
        preprocessor = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), numeric_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), categorical_cols)
        ])

        return Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", ExtraTreesClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ))
        ])

    threshold = 0.35

    if y.nunique() == 2 and y.value_counts().min() >= 2:
        X_fit, X_val, y_fit, y_val = train_test_split(
            X, y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        validation_model = build_model()
        validation_model.fit(X_fit, y_fit)

        probabilities = validation_model.predict_proba(X_val)[:, 1]

        best_f1 = -1

        for t in np.arange(0.10, 0.71, 0.02):
            pred = (probabilities >= t).astype(int)
            score = f1_score(y_val, pred, zero_division=0)

            if score > best_f1:
                best_f1 = score
                threshold = float(t)

    final_model = build_model()
    final_model.fit(X, y)

    return {
        "model": final_model,
        "columns": X.columns.tolist(),
        "threshold": threshold
    }


def predict_payshield(model, X_test):
    X = clean_payshield(X_test)

    for col in model["columns"]:
        if col not in X.columns:
            X[col] = np.nan

    X = X[model["columns"]]

    probabilities = model["model"].predict_proba(X)[:, 1]

    return (probabilities >= model["threshold"]).astype(int)


def clean_shopper(X):
    X = X.copy()
    X.columns = X.columns.astype(str).str.strip()

    X = X.drop(columns=["shopper_id"], errors="ignore")

    for col in X.columns:
        if X[col].dtype == "object":
            X[col] = X[col].astype(str).str.strip()

            X[col] = X[col].replace(
                ["NA", "N/A", "null", "None", "--", "unknown", ""],
                np.nan
            )

            s = (X[col].astype("string")
                 .str.replace(",", ".", regex=False)
                 .str.replace(r"[$£€]", "", regex=True)
                 .str.strip())

            numeric = pd.to_numeric(s, errors="coerce")

            if numeric.notna().mean() >= 0.80:
                X[col] = numeric
            else:
                X[col] = X[col].astype("string").str.lower()

    for col in X.select_dtypes(include=np.number):
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

    return X