import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier


from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Loading training data
train_df = pd.read_csv('shipments.csv')

# Convert timestamp columns to datetime
train_df["estimated_delivery_timestamp"] = pd.to_datetime(train_df["estimated_delivery_timestamp"], utc=True, errors="coerce")
train_df["actual_delivery_timestamp"] = pd.to_datetime(train_df["actual_delivery_timestamp"], utc=True, errors="coerce")

# Create target_late column indicating whether a shipment was delivered late (1) or on time (0)
train_df["target_late"] = (train_df["actual_delivery_timestamp"] > train_df["estimated_delivery_timestamp"])

# Setting target_late of undelivered shipments to missing (NA), since we cannot determine if they are late or not
train_df.loc[train_df["actual_delivery_timestamp"].isna(), "target_late"] = pd.NA

# Type casting for consistency
train_df['target_late'] = train_df['target_late'].astype('boolean')
train_df['target_exception'] = train_df['target_exception'].astype('boolean')

# Constructing target_issue column, which is a combination of target_late and target_exception, 
# since we want to capture both late deliveries and exceptions as "issues" in the supply chain.
train_df['target_issue'] = np.where(
    train_df['target_late'].fillna(False) | train_df['target_exception'].fillna(False),
    True,
    np.where(
        train_df['target_late'].isna() & (train_df['target_exception'] == False),
        np.nan,
        False
    )
)

# Excluding NaN target issue values for analysis
train_df = train_df[train_df['target_issue'].notna()]


# Calculate carrier issue rates and merge back to train_df
carrier_issue_rate = (
    train_df.groupby("carrier_name")["target_issue"]
    .mean()
    .reset_index()
    .rename(columns={"target_issue": "carrier_issue_rate"})
)

train_df = train_df.merge(carrier_issue_rate, on="carrier_name", how="left")

# Calculate carrier issue rates and merge back to train_df (explanation provided in 
# my analysis document, but essentially we are calculating the historical issue rate for each carrier 
# and using that as a feature in our model, since certain carriers may have higher rates of late deliveries 
# or exceptions than others)
lane_issue_rate = (
    train_df.groupby("lane_code")["target_issue"]
    .mean()
    .reset_index()
    .rename(columns={"target_issue": "lane_issue_rate"})
)

train_df = train_df.merge(lane_issue_rate, on="lane_code", how="left")

# Standardize service_level values
train_df["service_level"] = (
    train_df["service_level"]
    .astype(str)
    .str.strip()
    .str.upper()
)

# Calculate service level issue rates and merge back to train_df
service_level_issue_rate = (
    train_df.groupby("service_level")["target_issue"]
    .mean()
    .reset_index()
    .rename(columns={"target_issue": "service_level_issue_rate"})
)

train_df = train_df.merge(service_level_issue_rate, on="service_level", how="left")

print(train_df["target_issue"].value_counts(dropna=False))


# -----------------------------------------------------------------------------------

# Formatting pickup_timestamp as datetime
train_df["pickup_timestamp"] = pd.to_datetime(train_df["pickup_timestamp"], utc=True, errors="coerce")


# Convert datetimes to numeric values for logistic regression model  
train_df["pickup_timestamp_num"] = (
    train_df["pickup_timestamp"].astype("int64") // 10**9
)

train_df["estimated_delivery_timestamp_num"] = (
    train_df["estimated_delivery_timestamp"].astype("int64") // 10**9
)


# Defining target variable and features
target = "target_issue"

features = [
    "carrier_issue_rate",
    "service_level_issue_rate",
    "origin_country",
    "destination_country",
    "origin_city",
    "destination_city",
    "lane_issue_rate",
    "customs_required",
    "weight_kg",
    "declared_value_usd",
    "pickup_timestamp_num",
    "estimated_delivery_timestamp_num",
]

X_train = train_df[features]
y_train = train_df[target]
 
# Feature types

categorical_features = [
    "origin_country",
    "destination_country",
    "origin_city",
    "destination_city",
    "customs_required",
]

numeric_features = [
    "carrier_issue_rate",
    "service_level_issue_rate",
    "lane_issue_rate",
    "weight_kg",
    "declared_value_usd",
    "pickup_timestamp_num",
    "estimated_delivery_timestamp_num",
]

# Setup for logistic regression model

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

#Transformer for logistc regression
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# -----------------------------
# Logistic Regression Pipeline
# -----------------------------

# ORIGINAL MODEL
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

# -----------------------------
# Train model
# -----------------------------

model.fit(X_train, y_train)

print("Model training complete.")

# Predictions on training data
y_train_pred = model.predict(X_train)
y_train_prob = model.predict_proba(X_train)[:, 1]

print("TRAIN Classification Report:")
print(classification_report(y_train, y_train_pred))

print("\nTRAIN ROC-AUC:")
print(roc_auc_score(y_train, y_train_prob))

# Importing and processing test dataset, then applying model to generate predictions
test_df = pd.read_csv("shipments_holdout.csv")
test_df["pickup_timestamp"] = pd.to_datetime(test_df["pickup_timestamp"], utc=True, errors="coerce")
test_df["estimated_delivery_timestamp"] = pd.to_datetime(test_df["estimated_delivery_timestamp"], utc=True, errors="coerce")
test_df["pickup_timestamp_num"] = (
    test_df["pickup_timestamp"].astype("int64") // 10**9
)
test_df["estimated_delivery_timestamp_num"] = (
    test_df["estimated_delivery_timestamp"].astype("int64") // 10**9
)

test_df["target_late"] = (test_df["actual_delivery_timestamp"] > test_df["estimated_delivery_timestamp"])
test_df.loc[test_df["actual_delivery_timestamp"].isna(), "target_late"] = pd.NA
test_df["target_exception"] = test_df["exception_code"].notna()

test_df['target_late'] = test_df['target_late'].astype('boolean')
test_df['target_exception'] = test_df['target_exception'].astype('boolean')

test_df['target_issue'] = np.where(
    test_df['target_late'].fillna(False) | test_df['target_exception'].fillna(False),
    True,
    np.where(
        test_df['target_late'].isna() & (test_df['target_exception'] == False),
        np.nan,
        False
    )
)

# Dropping rows with NaN target_issue values, since we cannot determine if they are late or exception cases
test_df = test_df.dropna(subset=["target_issue"])

#Adding issue rates to test_df
test_df = test_df.merge(carrier_issue_rate, on="carrier_name", how="left")
test_df = test_df.merge(lane_issue_rate, on="lane_code", how="left")
test_df = test_df.merge(service_level_issue_rate, on="service_level", how="left")


# Build X_test and y_test

X_test = test_df[features]
y_test = test_df[target]

# Predictions for logistic regression model

y_pred = model.predict(X_test)

# Probabilities for Issue=True
y_prob = model.predict_proba(X_test)[:, 1]

# Metrics for logistic regression model on test set

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("\nROC-AUC:")
print(roc_auc_score(y_test, y_prob))