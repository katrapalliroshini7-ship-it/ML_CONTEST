import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


MISSING_VALUES = {"", "--", "na", "n/a", "nan", "none", "null", "unknown", "error"}
SENSOR_ERRORS = MISSING_VALUES | {"corrupt_sensor", "err_read"}
FLAGS = {
    "yes": 1.0, "true": 1.0, "1": 1.0, "1.0": 1.0,
    "no": 0.0, "false": 0.0, "0": 0.0, "0.0": 0.0,
}
MW_SUFFIX = r"(?i)\s*mw\s*$"
CURRENCY_SYMBOLS = r"[$£€]"


def _parse_numbers(text, unit_pattern):
    numbers = text.str.replace(unit_pattern, "", regex=True).str.replace(",", ".", regex=False)
    return pd.to_numeric(numbers.str.strip(), errors="coerce")


def _clean_columns(records, *, id_column, unit_pattern, flag_column=None, missing=MISSING_VALUES):
    frame = records.rename(columns=lambda name: str(name).strip()).drop(
        columns=id_column, errors="ignore"
    )
    for column in frame.select_dtypes(include=["object", "category", "string"]):
        text = frame[column].astype(str).str.strip()
        if column == flag_column:
            frame[column] = text.str.lower().map(FLAGS)
            continue

        numbers = _parse_numbers(text, unit_pattern)
        # A few bad readings can make a whole numeric CSV column arrive as text.
        if numbers.notna().mean() >= 0.75:
            frame[column] = numbers
        else:
            labels = text.str.lower()
            frame[column] = labels.mask(labels.isin(missing), np.nan).astype(object)
    return frame


def _preprocessor(features, *, scale=False):
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = [name for name in features if name not in numeric]
    numeric_steps = SimpleImputer(strategy="median")
    if scale:
        numeric_steps = Pipeline([("fill", numeric_steps), ("scale", RobustScaler())])
    categorical_steps = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_steps, numeric),
        ("categorical", categorical_steps, categorical),
    ])


def _clear_infinities(frame):
    numeric = frame.select_dtypes(include="number").columns
    frame[numeric] = frame[numeric].replace([np.inf, -np.inf], np.nan)
    return frame


def sanitize_substation_telemetry(raw_feed):
    readings = _clean_columns(
        raw_feed, id_column="record_id", unit_pattern=MW_SUFFIX,
        flag_column="is_weekend", missing=SENSOR_ERRORS,
    )
    measurements = readings.select_dtypes(include="number")
    if "ambient_temp_c" in measurements:
        temperature = measurements["ambient_temp_c"]
        readings["temp_squared"] = temperature ** 2
        if "relative_humidity_pct" in measurements:
            readings["cooling_heat_idx"] = temperature * measurements["relative_humidity_pct"] / 100
    return _clear_infinities(readings)


def train_gridvolt(X_train, y_train):
    readings = sanitize_substation_telemetry(X_train)
    load = _parse_numbers(pd.Series(y_train).astype(str), MW_SUFFIX)
    valid = np.isfinite(load)
    readings = readings.loc[valid]
    model = Pipeline([
        ("ct", _preprocessor(readings)),
        ("et_reg", ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1,
        )),
    ])
    model.fit(readings, load.loc[valid])
    return {"model": model, "columns": readings.columns.tolist()}


def predict_gridvolt(model, X_test):
    readings = sanitize_substation_telemetry(X_test).reindex(columns=model["columns"])
    try:
        return model["model"].predict(readings).astype(float)
    except (TypeError, ValueError):
        return np.zeros(len(readings), dtype=float)


def clean_merchant_transactions(tx_batch):
    transactions = _clean_columns(
        tx_batch, id_column="txn_id", unit_pattern=CURRENCY_SYMBOLS, flag_column="is_cross_border",
    )
    counts = transactions.select_dtypes(include="number")
    if "txn_velocity_1h" in counts and "txn_velocity_24h" in counts:
        daily = counts["txn_velocity_24h"]
        transactions["burst_velocity_ratio"] = counts["txn_velocity_1h"] / (daily + 1.0)
    return _clear_infinities(transactions)


def _fraud_threshold(model, transactions, labels):
    default = 0.35
    counts = labels.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        return default

    try:
        train_x, valid_x, train_y, valid_y = train_test_split(
            transactions, labels, test_size=0.2, stratify=labels, random_state=42,
        )
        model.fit(train_x, train_y)
        probabilities = model.predict_proba(valid_x)[:, 1]
    except (TypeError, ValueError):
        return default

    thresholds = np.arange(0.10, 0.71, 0.02)
    scores = [f1_score(valid_y, probabilities >= cutoff, zero_division=0) for cutoff in thresholds]
    return float(thresholds[np.argmax(scores)])


def train_payshield(X_train, y_train):
    transactions = clean_merchant_transactions(X_train)
    labels = pd.to_numeric(pd.Series(y_train).astype(str).str.strip(), errors="coerce")
    valid = labels.isin([0, 1])
    transactions = transactions.loc[valid]
    labels = labels.loc[valid].astype(int)

    model = Pipeline([
        ("prep", _preprocessor(transactions)),
        ("et_clf", ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )),
    ])
    threshold = _fraud_threshold(model, transactions, labels)
    model.fit(transactions, labels)
    return {"model": model, "columns": transactions.columns.tolist(), "threshold": threshold}


def predict_payshield(model, X_test):
    transactions = clean_merchant_transactions(X_test).reindex(columns=model["columns"])
    try:
        probabilities = model["model"].predict_proba(transactions)
    except (TypeError, ValueError):
        return np.zeros(len(transactions), dtype=int)
    if probabilities.shape[1] == 1:
        return np.zeros(len(transactions), dtype=int)
    return (probabilities[:, 1] >= model["threshold"]).astype(int)


def preprocess_shopper_profiles(shopper_records):
    shoppers = _clean_columns(shopper_records, id_column="shopper_id", unit_pattern=CURRENCY_SYMBOLS)
    activity = shoppers.select_dtypes(include="number")
    if "annual_spend_usd" in activity and "purchase_frequency_yr" in activity:
        frequency = activity["purchase_frequency_yr"]
        shoppers["spend_per_purchase"] = activity["annual_spend_usd"] / (frequency + 1.0)
    return _clear_infinities(shoppers)


def train_shopsphere(X_train):
    shoppers = preprocess_shopper_profiles(X_train)
    preprocessor = _preprocessor(shoppers, scale=True)
    scaled_profiles = preprocessor.fit_transform(shoppers)
    clusters = KMeans(n_clusters=5, random_state=42, n_init=10, max_iter=300)
    clusters.fit(scaled_profiles)
    return {
        "preprocessor": preprocessor,
        "cluster_model": clusters,
        "columns": shoppers.columns.tolist(),
    }


def predict_shopsphere(model, X_test):
    shoppers = preprocess_shopper_profiles(X_test).reindex(columns=model["columns"])
    try:
        profiles = model["preprocessor"].transform(shoppers)
        return model["cluster_model"].predict(profiles).astype(int)
    except (TypeError, ValueError):
        return np.zeros(len(shoppers), dtype=int)
