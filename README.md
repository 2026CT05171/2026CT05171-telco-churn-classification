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

## 4. How to Run
1. Download the dataset from the Kaggle link above and keep the file name `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
2. Open the notebook inside the `model/` folder in Google Colab or Jupyter (or on the BITS Virtual Lab).
3. Upload the dataset CSV to the same location as the notebook.
4. Install the libraries with `pip install -r requirements.txt`.
5. Run all cells from top to bottom. The notebook trains the five models and prints the results table.
6. `test_data.csv` is the 20% test split (1,405 rows) saved from the notebook.

## 5. Preprocessing
- Dropped the `customerID` column because it is only an identifier.
- Converted `TotalCharges` from text to numbers, which exposed 11 blank values as missing.
- Removed 22 duplicate rows.
- Converted the target `Churn` from Yes/No to 1/0.
- Split the data 80:20 into train (5,616 rows) and test (1,405 rows) using a stratified split with `random_state=42`, so both parts keep the same churn ratio.
- Numeric columns: missing values filled with the median, then scaled with StandardScaler.
- Categorical columns: missing values filled with the most frequent value, then one-hot encoded (45 features in total after encoding).
- All preprocessing was fitted on the training data only and then applied to the test data, to avoid data leakage.

## 6. Model Configurations
| Model | Settings |
| --- | --- |
| Logistic Regression | max_iter=1000, random_state=42 |
| Decision Tree | max_depth=5, random_state=42 |
| kNN | n_neighbors=5 |
| Naive Bayes (Gaussian) | default settings |
| Random Forest (Ensemble) | n_estimators=100, random_state=42 |

## 7. Models Used and Results

### Comparison Table
| **ML Model Name** | **Accuracy** | **AUC** | **Precision** | **Recall** | **F1** | **MCC** |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression** | 0.8028 | 0.8403 | 0.6610 | 0.5242 | 0.5847 | 0.4630 |
| **Decision Tree** | 0.7943 | 0.8296 | 0.6203 | 0.5753 | 0.5969 | 0.4597 |
| **kNN** | 0.7530 | 0.7699 | 0.5378 | 0.4785 | 0.5064 | 0.3435 |
| **Naive Bayes** | 0.6861 | 0.8092 | 0.4501 | 0.8360 | 0.5851 | 0.4132 |
| **Random Forest (Ensemble)** | 0.7815 | 0.8112 | 0.6173 | 0.4597 | 0.5270 | 0.3960 |

### Graphical Comparison of All Metrics
![Model comparison across all metrics](model_comparison.png)

### Class Distribution of the Target (Churn)
![Class distribution of churn](class_distribution.png)
