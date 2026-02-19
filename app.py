import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="AI Powered Alternate Credit Scoring", layout="wide")

st.title("AI Powered Alternate Credit Scoring Dashboard")
st.write("Portfolio-level creditworthiness assessment using alternative data signals.")

# Load model + features
model = joblib.load("credit_model.pkl")
features = joblib.load("credit_features.pkl")

# Load dataset
data = pd.read_csv("data/cs-training.csv")
data.drop(columns=["Unnamed: 0"], inplace=True)
data.rename(columns={"SeriousDlqin2yrs": "default"}, inplace=True)

# Simulated alternative signals (same as training)
np.random.seed(42)
data["utility_payment_score"] = np.random.uniform(0.6, 1.0, len(data))
data["digital_payment_ratio"] = np.random.uniform(0.3, 1.0, len(data))
data["ecommerce_activity_score"] = np.random.uniform(0.4, 1.0, len(data))
data["income_stability_index"] = np.random.uniform(0.5, 1.0, len(data))

# Remove protected attribute
if "age" in data.columns:
    data.drop(columns=["age"], inplace=True)

data.fillna(data.median(numeric_only=True), inplace=True)

X = data[features]

# Predict risk
data["default_probability"] = model.predict_proba(X)[:,1]

# Convert to credit score (850 scale)
data["credit_score"] = (1 - data["default_probability"]) * 850

# Categorize
def categorize(score):
    if score > 650:
        return "Eligible"
    elif score > 500:
        return "Review"
    else:
        return "High Risk"

data["decision"] = data["credit_score"].apply(categorize)

# -------------------------
# Dashboard Sections
# -------------------------

col1, col2, col3 = st.columns(3)

col1.metric("Total Applicants", len(data))
col2.metric("Average Credit Score", round(data["credit_score"].mean()))
col3.metric("Eligible Applicants", (data["decision"]=="Eligible").sum())

st.subheader("Decision Distribution")
st.bar_chart(data["decision"].value_counts())

st.subheader("Credit Score Distribution")
st.line_chart(data["credit_score"])

st.subheader("Sample Applicants")
st.dataframe(
    data[["credit_score", "decision", "default_probability"]].head(50)
)

st.subheader("Top Global Feature Importance")
feature_importance = pd.Series(
    model.feature_importances_, index=features
).sort_values(ascending=False)

st.dataframe(feature_importance.head(10))
