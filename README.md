# Customer Churn Prediction with Oversampling Techniques

## Project Overview

This project tackles the problem of **customer churn prediction** using the Telco Customer Churn dataset. The dataset is highly imbalanced (only ~27% churn cases), so the main focus is applying and comparing five different **oversampling techniques** to improve model performance on the minority class.

The goal is to identify which oversampling method and which machine learning model work best for predicting customer churn, enabling telecom companies to proactively retain at‑risk customers.

## Dataset

- **Source**: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)
- **Rows**: 7,043
- **Features**: 21 (demographics, account info, services subscribed, charges)
- **Target**: `Churn` (Yes/No)

## Key Challenges

- **Class Imbalance**: 5,164 No vs. 1,857 Yes → only 26.5% churn cases.
- **Mixed Data Types**: Numerical and categorical features.
- **Missing Values**: 11 missing values in `TotalCharges`.
- **Multicollinearity**: Potential correlation among features.

## Oversampling Methods Compared

| Method | Description |
|--------|-------------|
| **RandomOverSampler** | Randomly duplicates minority class samples. |
| **SMOTE** | Creates synthetic samples by interpolating between minority instances. |
| **BorderlineSMOTE** | Generates synthetic samples only from borderline minority instances. |
| **SVMSMOTE** | Uses SVM support vectors to generate samples near the decision boundary. |
| **ADASYN** | Adaptively generates more samples for harder‑to‑learn minority instances. |

## Pipeline Steps

1. **Data Preprocessing**
   - Handle missing values (median imputation)
   - Label encoding for binary/multiclass categorical features
   - One‑hot encoding for `Contract` and `PaymentMethod`
   - Min‑Max scaling after train/test split

2. **Train/Test Split** (stratified, 80/20)

3. **Oversampling** (applied only to training data)

4. **Feature Selection**
   - Sequential Forward Selection (SFS) with Gradient Boosting
   - Select top 9 features based on cross‑validated accuracy

5. **Multicollinearity Check**
   - Variance Inflation Factor (VIF) – all VIF < 5

6. **Model Training & Evaluation**
   - 10‑fold Stratified Cross‑Validation
   - Models tested: Decision Tree, Random Forest, Extra Trees, MLP, KNN, Logistic Regression, Gradient Boosting, XGBoost, LightGBM, Stacking
   - Evaluation metrics: Accuracy and F1‑score

7. **Final Evaluation** on original (not oversampled) test set

## Results Summary

| Oversampling Method | Best Model | Cross‑val F1 | Test Accuracy |
|---------------------|------------|--------------|----------------|
| RandomOverSampler   | Stacking    | 0.878        | 78.0%          |
| SMOTE               | XGBoost     | 0.842        | 79.0%          |
| BorderlineSMOTE     | XGBoost     | 0.843        | 78.3%          |
| SVMSMOTE            | XGBoost     | 0.842        | 79.1%          |
| ADASYN              | XGBoost     | 0.835        | 78.0%          |

**Key Insight**: SVMSMOTE with XGBoost achieved the highest test accuracy (79.1%). Stacking provided the best cross‑validation F1‑score (0.878). All oversampling methods improved model ability to detect churn compared to an imbalanced baseline.

## Technologies Used

- Python 3.7
- Pandas, NumPy, Matplotlib, Seaborn
- Scikit‑learn (preprocessing, model selection, metrics, feature selection)
- Imbalanced‑learn (oversampling)
- XGBoost, LightGBM
- MLxtend (Sequential Feature Selector)

