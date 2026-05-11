# Baseline model using majority class prediction. Baseline model starts on line 112.

# Imports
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

#Loading training data
train_df = pd.read_csv('shipments.csv')

# Convert timestamp columns to datetime
train_df["estimated_delivery_timestamp"] = pd.to_datetime(train_df["estimated_delivery_timestamp"], utc=True, errors="coerce")
train_df["actual_delivery_timestamp"] = pd.to_datetime(train_df["actual_delivery_timestamp"], utc=True, errors="coerce")

# Create target_late column indicating whether a shipment was delivered late (1) or on time (0)
train_df["target_late"] = (train_df["actual_delivery_timestamp"] > train_df["estimated_delivery_timestamp"])

# Setting target_late of undelivered shipments to missing (NA), since we cannot determine if they are late or not
train_df.loc[train_df["actual_delivery_timestamp"].isna(), "target_late"] = pd.NA


# Constructing target_issue column, which is a combination of target_late and target_exception, 
# since we want to capture both late deliveries and exceptions as "issues" in the supply chain.

train_df['target_late'] = train_df['target_late'].astype('boolean')
train_df['target_exception'] = train_df['target_exception'].astype('boolean')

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

target = "target_issue"

features = [
    "origin_country",
    "destination_country",
    "origin_city",
    "destination_city",
    "customs_required",
    "weight_kg",
    "declared_value_usd",
]

#Printing train_df features
print(train_df.head(1))
# Defining training data
X_train = train_df[features]
y_train = train_df[target]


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
# test_df = test_df.dropna(subset=["target_late"])

# Build X_test and y_test

X_test = test_df[features]
y_test = test_df[target]

# BASELINE CLASSIFIER
from sklearn.dummy import DummyClassifier

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

y_pred_base = baseline.predict(X_test)
y_prob_base = baseline.predict_proba(X_test)[:, 1]

from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

print("BASELINE Classification Report:")
print(classification_report(y_test, y_pred_base))

print("\nBASELINE Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_base))

print("\nBASELINE ROC-AUC:")
print(roc_auc_score(y_test, y_prob_base))
