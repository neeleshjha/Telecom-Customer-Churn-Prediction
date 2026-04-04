# 📡 Telecom Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![Classification](https://img.shields.io/badge/Task-Binary%20Classification-purple)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Table of Contents

- [Business Objective](#-business-objective)
- [Problem Statement](#-problem-statement)
- [Solution Approach](#-solution-approach)
- [Dataset](#-dataset)
- [Project Workflow](#-project-workflow)
- [Models & Evaluation](#-models--evaluation)
- [Key Business Insights](#-key-business-insights)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)

---

## 🎯 Business Objective

Customer churn is one of the most critical problems for telecommunications companies — annual churn rates typically exceed **10%**, and acquiring a new customer costs 5–7× more than retaining an existing one. The objective of this project is to build a **predictive classification model** that identifies customers at high risk of churning, enabling the business to proactively launch targeted retention campaigns before customers leave.

---

## ❓ Problem Statement

Telecom companies operate with large, complex customer datasets spanning hundreds of features across multiple billing months. The core challenges are:

- Identifying which customers are likely to churn **before** they do.
- Handling **class imbalance** (churners are a small minority of total customers).
- Dealing with **high dimensionality** (226 raw features) and **significant missing data**.
- Selecting the most predictive features to keep models interpretable and actionable.

This is a **binary classification problem**: predict whether a customer will churn (`1`) or remain loyal (`0`), conditioned on their usage patterns, recharge behaviour, and plan details.

---

## 💡 Solution Approach

A multi-stage pipeline was developed to address the above challenges:

1. **Missing Value Treatment** — Three-tier imputation: zero-imputation for recharge columns, categorical `-1` encoding for category columns, and **MICE (Multiple Imputation by Chained Equations)** for remaining numerical columns.
2. **High-Value Customer Filtering** — Retained only top 30% customers by average recharge amount (June–July), reducing noise and focusing on the most commercially valuable segment.
3. **Churn Derivation** — Customers with zero call minutes AND zero internet usage in Month 9 were labelled as churned.
4. **Feature Engineering** — Derived 8 delta features representing month-over-month behavioural changes (ARPU diff, MOU diff, recharge diff, etc.).
5. **Outlier Treatment** — K-sigma (3σ) capping applied to all numerical features.
6. **Dimensionality Reduction** — PCA retaining 60 components (~90% variance) applied via pipeline before modelling.
7. **Model Building** — Logistic Regression (with PCA) and Random Forest, both with class-weight tuning for imbalance.
8. **Hyperparameter Tuning** — GridSearchCV with StratifiedKFold (5 folds), optimising ROC-AUC.
9. **Feature Importance** — Random Forest feature importances used to select the top 9 most predictive features.
10. **Model Serialisation** — Best model saved via `joblib` for deployment.

---

## 📊 Dataset

### Notebook Dataset (Large-Scale)

| Property | Details |
|---|---|
| **Rows** | 99,999 customer records |
| **Columns** | 226 raw features |
| **High-value customers (filtered)** | ~30,000 |
| **Churn Rate** | ~9–10% (imbalanced) |
| **Time Period** | 4 months (June = 6, July = 7, August = 8, September = 9) |

### Deployment Dataset (Simplified)

| Property | Details |
|---|---|
| **File** | `telecommunications_churn_.xlsx` |
| **Rows** | ~3,333 records |
| **Columns** | 19 features |

### Feature Descriptions (Deployment Dataset)

| Feature | Type | Description |
|---|---|---|
| `account_length` | Integer | How long the account has been active |
| `voice_mail_plan` | Binary (0/1) | Whether customer has a voicemail plan |
| `voice_mail_messages` | Integer | Number of voicemail messages |
| `international_plan` | Binary (0/1) | Whether customer has an international plan |
| `day_mins` | Float | Minutes used during the day |
| `day_calls` | Integer | Number of calls during the day |
| `day_charge` | Float | Charge for day usage |
| `evening_mins` | Float | Minutes used during the evening |
| `evening_calls` | Integer | Number of calls during the evening |
| `evening_charge` | Float | Charge for evening usage |
| `night_mins` | Float | Minutes used during the night |
| `night_calls` | Integer | Number of calls during the night |
| `night_charge` | Float | Charge for night usage |
| `international_mins` | Float | Minutes used for international calls |
| `international_calls` | Integer | Number of international calls |
| `international_charge` | Float | Charge for international calls |
| `customer_service_calls` | Integer | Number of calls to customer service |
| `total_charge` | Float | Total monthly charge |
| `churn` | Binary (0/1) | **Target** — 1 = churned, 0 = loyal |

---

## 🔄 Project Workflow

```
Raw Data (99,999 rows × 226 cols)
        │
        ▼
    Missing Value Treatment
    ├── Zero imputation → recharge columns (min value ≥ 1)
    ├── Categorical imputation → -1 as new category
    ├── Drop columns with >70% missing values
    └── MICE imputation → remaining numerical columns
        │
        ▼
    High-Value Customer Filtering
    └── Retain customers with avg recharge ≥ 70th percentile (Jun–Jul)
        → ~30,001 customers retained
        │
        ▼
    Churn Derivation (Target Variable)
    └── Churn = 1 if (total_calls_mou_9 == 0 AND total_internet_mb_9 == 0)
        → Churn rate: ~9–10%
        │
        ▼
    Feature Engineering (Delta Features — Month 8 vs Avg of 6 & 7)
    ├── arpu_diff, onnet_mou_diff, offnet_mou_diff
    ├── roam_ic_mou_diff, roam_og_mou_diff
    ├── total_og_mou_diff, total_ic_mou_diff
    └── total_rech_amt_diff
        │
        ▼
    Drop Month-9 Columns (churn month — data leakage prevention)
        │
        ▼
    Outlier Treatment
    └── K-sigma capping (k=3) on all numerical features
        │
        ▼
    Train / Test Split (75% / 25%, Stratified)
        │
        ▼
    Categorical Encoding
    └── Target-mean encoding for night_pck_user and fb_user columns
        │
        ▼
    Model 1: PCA + Logistic Regression
    ├── StandardScaler → PCA (60 components) → LogisticRegression
    ├── class_weight = {0: 0.1, 1: 0.9} for imbalance
    └── GridSearchCV: C ∈ [0.1–10], penalty ∈ [l1, l2], n_components ∈ [60, 80]
        │
        ▼
    Model 2: Random Forest
    ├── class_weight = {0: 0.1, 1: 0.9}
    ├── GridSearchCV: criterion ∈ [gini, entropy], max_features ∈ [auto, 0.4]
    └── OOB score computed
        │
        ▼
    Feature Importance (Random Forest)
    └── Top 9 features selected for final lightweight model
        │
        ▼
    Final Model: Logistic Regression on Top 9 Features
    └── Saved with joblib → models/rf_model.pkl
        │
        ▼
    Streamlit Deployment
```

---

## 🤖 Models & Evaluation

### Model 1 — PCA + Logistic Regression (Best Model)

- **Pipeline:** `StandardScaler → PCA(60 components) → LogisticRegression`
- **Class weight:** `{0: 0.1, 1: 0.9}` to prioritise churn detection.
- **Best from GridSearchCV** — tuned on C, penalty, and PCA components.
- **Observation:** Best balance of sensitivity and AUC among all models tested.

### Model 2 — Random Forest

- **Class weight:** `{0: 0.1, 1: 0.9}`, OOB score enabled.
- **GridSearchCV** on criterion and max_features.
- **Outcome:** Poor sensitivity compared to PCA + Logistic Regression — churners (minority class) were harder to identify.

### Model 3 — Logistic Regression on Top 9 Features (Deployment Model)

- Features selected via RF importance: `total_ic_mou_8`, `total_rech_amt_diff`, `total_og_mou_8`, `arpu_8`, `roam_ic_mou_8`, `roam_og_mou_8`, `std_ic_mou_8`, `av_rech_amt_data_8`, `std_og_mou_8`.
- Trained with `StandardScaler + LogisticRegression`, GridSearchCV on C and penalty.
- **Most interpretable and deployment-ready model.**

### Evaluation Metrics

| Metric | Reason Used |
|---|---|
| **ROC-AUC** | Primary metric — handles class imbalance well |
| **Sensitivity (Recall for churners)** | Critical — missing a churner is more costly than a false alarm |
| **Specificity** | Ensures loyal customers aren't over-targeted |
| **Confusion Matrix** | Full picture of prediction breakdown |

---

## 📈 Key Business Insights

- **Roaming usage** is the strongest predictor of churn — customers using roaming services are significantly more likely to leave, suggesting rates may be too high or service quality is poor.
- **STD (Standard Distance Dialling) and ISD (International Subscriber Dialling)** usage patterns in Month 8 are strong early churn signals. High-volume users who suddenly reduce usage are at risk.
- **Month-over-month ARPU drop** (average revenue per user) is a leading indicator — customers whose recharge amounts decline sharply from Months 6–7 to Month 8 are high-risk.
- **Customer service call frequency** correlates with dissatisfaction; customers making multiple calls before churning are identifiable early.
- **Recommendation:** The telecom company should develop targeted roaming packs, STD/ISD bundles, and proactive customer support outreach based on these signals.

---

## 📁 Project Structure

```
telecom-churn-prediction/
│
├── data/
│   ├── telecom_churn_data.csv                    # Large-scale raw dataset (notebook)
│   └── telecommunications_churn_.xlsx            # Simplified deployment dataset
│
├── notebooks/
│   └── telecom_churn_case_study.ipynb            # Full EDA + Modelling notebook
│
├── app/
│   └── app.py                                    # Streamlit deployment app
│
├── models/
│   └── rf_model.pkl                              # Saved best model (joblib)
│
├── docs/
│   └── Business_Requirement_P576.docx            # Business requirement document
│
├── requirements.txt                              # Python dependencies
├── .gitignore                                    # Files excluded from version control
├── LICENSE                                       # MIT License
└── README.md                                     # Project documentation (this file)
```

---

## 🛠 Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.8+ | Core language |
| Pandas, NumPy | Data manipulation |
| Matplotlib, Seaborn | EDA visualisation |
| Scikit-learn | Preprocessing, PCA, Logistic Regression, Random Forest, GridSearchCV |
| imbalanced-learn | Sensitivity/specificity metrics for imbalanced classification |
| fancyimpute (MICE) | Advanced missing value imputation |
| joblib | Model serialisation |
| Streamlit | Web application deployment |
| Jupyter Notebook | Development environment |
| openpyxl | Excel file I/O |

---
