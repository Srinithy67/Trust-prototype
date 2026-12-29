# AI-Powered Alternate Credit Scoring Engine

An AI-powered credit scoring system designed to improve financial inclusion for individuals and MSMEs with limited traditional credit history. It combines machine learning and alternative behavioral data to assess creditworthiness transparently.

## Solution Overview

- Uses **XGBoost** to predict default probability.
- Converts risk probability into a credit score (0–850).
- Simulates alternative signals such as utility payments, digital transactions, e-commerce activity, and income stability.
- Uses SMOTE to handle class imbalance.
- Excludes protected attributes like age from model training.
- Integrates **Google Gemini** for explanations and interactive underwriting assistance.

## Architecture

Data → Feature Engineering → SMOTE → XGBoost Scoring → Credit Score Mapping → Gemini Intelligence Layer → Streamlit Dashboard

## Core Modules

### 1. Portfolio Overview (XGBoost)
- Bulk applicant scoring, portfolio analytics, KPIs, and feature importance.

### 2. Applicant Explanation (Gemini)
- Generates plain-English credit explanations.
- Identifies risk factors and positive signals.
- Provides actionable improvement recommendations.
- References applicable lending policies.

### 3. Underwriter Copilot (Gemini Tool Calling)
- Investigates applicant profiles and lending decisions.
- Performs what-if simulations by rerunning XGBoost.
- Verifies fairness-related model constraints.
- Scores hypothetical applicant profiles.
- Displays tool calls, inputs, and actual model outputs for transparency.

## Tech Stack

Python 3.13, Pandas, NumPy, Scikit-learn, XGBoost, SMOTE, Google Gemini API, Streamlit, GitHub, Streamlit Cloud.

## Key Features

- ML-based credit risk prediction.
- Alternative data integration.
- Gemini-powered explanations and tool calling.
- Interactive credit simulations.
- Fairness-aware scoring.
- Portfolio risk dashboard.

## Future Improvements

- Real-time transaction ingestion.
- SHAP-based explainability.
- Fairness auditing using Disparate Impact Ratio.
- REST API and core banking integration.

## Societal Impact

Promotes financial inclusion by helping lenders assess underbanked individuals and MSMEs through alternative behavioral signals, while making credit decisions more transparent and actionable.
