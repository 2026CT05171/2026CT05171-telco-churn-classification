# Telco Customer Churn Classification

## 1. Problem Statement
A telecom company loses revenue when customers leave (churn). The goal of this project is to build and compare five machine learning classification models that predict whether a customer will churn (Yes/No) from their account, service and demographic details. The models are compared using six evaluation metrics to find the best one for this dataset.

## 2. Dataset Description
- **Source:** Telco Customer Churn dataset, Kaggle (https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Original size:** 7,043 customers and 21 columns
- **After cleaning:** 7,021 rows and 19 features (the `customerID` column was dropped and 22 duplicate rows were removed)
- **Target variable:** `Churn` (0 = customer stayed, 1 = customer left)
- **Class distribution:** about 73.5% stayed and 26.5% left, so the dataset is imbalanced
- **Missing values:** `TotalCharges` had 11 blank entries, which were filled with the median
- **Feature groups:**
  - Demographics: gender, SeniorCitizen, Partner, Dependents
  - Services: PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
  - Account: tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges

## 3. GitHub Repository Link
https://github.com/2026CT05171/2026CT05171-telco-churn-classification
