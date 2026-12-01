# UPI-FRAUD

import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Streamlit page configuration
st.set_page_config(
    page_title="FRAUD DETECTION SYSTEM",
    page_icon="🔒",
    layout="centered"
)

st.title("🔒 UPI Fraud Detection System")
st.write("Machine Learning Based Transaction Analysis")

# Generate sample dataset
np.random.seed(42)

n = 5000

amount = np.random.randint(100, 50000, n)
hour = np.random.randint(0, 24, n)
new_beneficiary = np.random.randint(0, 2, n)
device_changed = np.random.randint(0, 2, n)
transaction_last_hour = np.random.randint(1, 10, n)

# Calculate fraud probability
fraud_probability = (
    0.05
    + (amount > 20000) * 0.20
    + (hour < 5) * 0.15
    + new_beneficiary * 0.20
    + device_changed * 0.15
    + (transaction_last_hour > 5) * 0.15
)

fraud_probability = np.clip(
    fraud_probability, 0, 0.95
)

is_fraud = np.random.binomial(
    1, fraud_probability
)

# Create DataFrame
data = pd.DataFrame({
    "amount": amount,
    "hour": hour,
    "new_beneficiary": new_beneficiary,
    "device_changed": device_changed,
    "transaction_last_hour": transaction_last_hour,
    "is_fraud": is_fraud
})

# Separate features and target
X = data.drop("is_fraud", axis=1)
y = data["is_fraud"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train machine learning model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

st.subheader("Model Performance")

col1, col2 = st.columns(2)

col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
col2.metric("Precision", f"{precision * 100:.2f}%")

col3, col4 = st.columns(2)

col3.metric("Recall", f"{recall * 100:.2f}%")
col4.metric("F1 Score", f"{f1 * 100:.2f}%")

# Transaction details
st.subheader("Enter Transaction Details")

user_amount = st.number_input(
    "Transaction Amount (₹)",
    min_value=100,
    max_value=100000,
    value=45000
)

user_hour = st.slider(
    "Transaction Hour",
    0, 23, 2
)

user_beneficiary = st.selectbox(
    "New Beneficiary?",
    ["No", "Yes"]
)

user_device = st.selectbox(
    "Device Changed?",
    ["No", "Yes"]
)

user_transactions = st.slider(
    "Transactions in Last Hour",
    1, 10, 6
)

# Fraud prediction
if st.button("PREDICT FRAUD"):

    # Prepare all five input features
    user_data = pd.DataFrame([{
        "amount": user_amount,
        "hour": user_hour,
        "new_beneficiary": 1 if user_beneficiary == "Yes" else 0,
        "device_changed": 1 if user_device == "Yes" else 0,
        "transaction_last_hour": user_transactions
    }])

    # Prediction
    prediction = model.predict(user_data)[0]

    # Fraud probability
    probability = model.predict_proba(user_data)[0][1]

    st.subheader("Transaction Analysis")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    if prediction == 1:
        st.error(
            "⚠️ ALERT: Potentially Suspicious Transaction"
        )
    else:
        st.success(
            "✅ TRANSACTION CLASSIFIED AS LIKELY LEGITIMATE"
        )

# Display confusion matrix
with st.expander("View Model Evaluation Details"):

    st.write("Confusion Matrix")

    st.write(confusion_matrix(y_test, y_pred))

    st.write("Classification Report")

    st.text(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )
