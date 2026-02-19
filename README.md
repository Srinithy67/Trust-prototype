AI Powered Alternate Credit Scoring
Problem Statement

Millions of individuals and MSMEs lack traditional credit history, making them financially excluded from formal lending systems. This project builds an AI-powered alternate credit scoring engine that leverages behavioral and alternative data signals to assess creditworthiness fairly and transparently.

Solution Overview

This system:

Uses machine learning (XGBoost) to predict default probability

Converts risk probability into a credit score (0–850 scale)

Simulates alternative data signals:

Utility payment consistency

Digital payment ratio

E-commerce activity score

Income stability index

Removes protected attributes (e.g., age) to reduce bias

Handles class imbalance using SMOTE

Provides a portfolio-level Streamlit dashboard

Architecture

Data → Feature Engineering → ML Risk Scoring → Credit Score Mapping → Dashboard Visualization

Modules:

Data ingestion (public dataset)

Alternative data feature simulation

SMOTE balancing

XGBoost scoring engine

Credit score conversion

Streamlit dashboard

Tech Stack

Python 3.13

Pandas / NumPy

Scikit-learn

XGBoost

SMOTE (imbalanced-learn)

Streamlit

GitHub + Streamlit Cloud

How to Run Locally
pip install -r requirements.txt
python train_model.py
streamlit run app.py

Deployment

The application is deployed on Streamlit Cloud.

Key Features

AI-based credit risk scoring

Alternative data integration

Fairness-aware design

Portfolio risk dashboard

Scalable architecture design

Future Improvements

Real-time transaction ingestion

SHAP-based explainability

Fairness auditing metrics (Disparate Impact Ratio)

Production-ready API deployment

Integration with core banking systems

Societal Impact

This system promotes financial inclusion by enabling credit access for underbanked populations using alternative behavioral signals instead of rigid traditional scoring models.