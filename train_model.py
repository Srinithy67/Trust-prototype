import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import joblib

print("Loading dataset...")
data = pd.read_csv("data/cs-training.csv")

# Remove unwanted column
data.drop(columns=["Unnamed: 0"], inplace=True)

# Rename target
data.rename(columns={"SeriousDlqin2yrs": "default"}, inplace=True)

# -----------------------------
# Simulate Alternative Data Signals
# -----------------------------
np.random.seed(42)

data["utility_payment_score"] = np.random.uniform(0.6, 1.0, len(data))
data["digital_payment_ratio"] = np.random.uniform(0.3, 1.0, len(data))
data["ecommerce_activity_score"] = np.random.uniform(0.4, 1.0, len(data))
data["income_stability_index"] = np.random.uniform(0.5, 1.0, len(data))

# Remove protected attribute (fairness)
if "age" in data.columns:
    data.drop(columns=["age"], inplace=True)

# Fill missing values
data.fillna(data.median(), inplace=True)

X = data.drop("default", axis=1)
y = data["default"]

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Applying SMOTE...")
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print("Training XGBoost model...")
model = XGBClassifier(eval_metric="logloss")
model.fit(X_train_sm, y_train_sm)

print("Evaluating model...")
proba = model.predict_proba(X_test)[:, 1]
pred = model.predict(X_test)

print("AUC Score:", roc_auc_score(y_test, proba))
print(classification_report(y_test, pred))

# Save model and features
joblib.dump(model, "credit_model.pkl")
joblib.dump(X.columns.tolist(), "credit_features.pkl")

print("Model saved successfully.")
