# 📡 Telecom Customer Intelligence

### Turning customer data into decisions at *Nile Connect* — an end-to-end Machine Learning case study

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-189AB4)
![Status](https://img.shields.io/badge/Type-Capstone%20Project-success)

---

## 📌 Table of Contents
1. [Overview](#-overview)
2. [Educational Purpose](#-educational-purpose)
3. [Project Structure (8 Parts)](#-project-structure-8-parts)
4. [Datasets](#-datasets)
5. [Tech Stack](#-tech-stack)
6. [Results & Key Findings](#-results--key-findings)
7. [Limitations](#-limitations--honest-notes)
8. [Repository Layout](#-repository-layout)
9. [How to Run](#-how-to-run)

---

## 🎯 Overview

**Nile Connect** is a *fictional* Egyptian telecom operator. This project simulates a data science engagement around four connected business questions:

| # | Challenge | Question | ML task |
|---|-----------|----------|---------|
| 1 | **Customer Churn** | Who is likely to leave, and why? | Classification |
| 2 | **Monthly Billing** | What drives a customer's monthly bill? | Regression |
| 3 | **Customer Segmentation** | What distinct usage behaviours exist? | Clustering |
| 4 | **Service Bundles** | Which services are bought together? | Association rules |

**Analytical journey:** Data audit → EDA → Regression → Churn classification → Cross-validation & tuning → Clustering & PCA → Association rules → Integrated business recommendations.

## 🎓 Educational Purpose

This repo is both a **complete practical ML project** and a **revision resource for students and beginners**. It is not just model training: every part walks through *what* a technique does, *why* it was chosen, *where* it was applied, and *how* to interpret its results — ending with business recommendations.

---

## 🧩 Project Structure (8 Parts)

### Part 1 — Data Understanding & Cleaning
Dataset exploration, data-quality audit, missing values, duplicates, text standardisation, outlier review (IQR), EDA, churn distribution and correlation analysis.
- 15 exact duplicate rows removed from `customers.csv` (→ 3,000 unique customers).
- Missing values were **kept** and imputed *inside* modelling pipelines (prevents leakage).
- Outliers were **investigated, not blindly deleted** — an unusual value is not necessarily an invalid one.
- Repeated transaction IDs are expected (one basket → many services), so they are not duplicates.

### Part 2 — Monthly Bill Prediction
Simple vs Multiple Linear Regression, one-hot encoding of categoricals, median/most-frequent imputation, evaluation with **R², MAE, RMSE**, coefficient interpretation and residual analysis.

### Part 3 — Customer Churn Prediction
Seven classifiers: **Logistic Regression, Decision Tree, SVM, KNN, Gaussian Naive Bayes, Random Forest, XGBoost.**
Stratified 80/20 split (`random_state=42`), imputation + scaling + one-hot encoding in pipelines, **Accuracy / Precision / Recall / F1**, confusion matrices (FP vs FN), business-cost analysis and feature importance.

### Part 4 — Model Evaluation & Hyperparameter Tuning
**Stratified 5-Fold CV** (F1 on the churn class), **GridSearchCV** (Decision Tree), **RandomizedSearchCV** (Random Forest), model comparison and final evaluation.
*Why it matters:* a single split can flatter or punish a model depending on which customers land in the test set; CV measures stability, and tuning adapts model complexity to the data.

### Part 5 — Customer Segmentation
Feature scaling (essential for distance-based methods), **K-Means** (Elbow + Silhouette), **Hierarchical Agglomerative Clustering** (dendrogram, Ward/average linkage), **DBSCAN** (k-distance plot), **PCA**, cluster profiling and business interpretation.

### Part 6 — Service Association Analysis
Market Basket Analysis: transactions → basket matrix, **Apriori**, frequent itemsets, association rules with **Support, Confidence, Lift**, and how they translate into bundle offers.

### Part 7 — Supervised + Unsupervised Integration
Cluster labels are matched to customers by `customer_id`, churn is compared across segments, and two Logistic Regression pipelines (with/without `Cluster`) test whether segments add predictive value.

### Part 8 — Business Insights & Final Report
Technical findings are turned into recommendations for **retention, pricing/billing, segmentation and service-bundle strategy**.

---

## 🗂 Datasets

| File | Shape | Used in | Content |
|------|-------|---------|---------|
| `customers.csv` | 3,015 × 18 (3,000 after de-duplication) | Parts 1–4, 7 | Demographics, subscription, usage, billing, `churn` label |
| `usage_behavior.csv` | 2,000 × 13 | Parts 5, 7 | Behavioural usage features (data, streaming, gaming, roaming, calls…) |
| `service_transactions.csv` | 12,993 × 2 | Part 6 | `transaction_id`, `service` (→ 4,500 baskets × 13 services) |

> 📂 The three CSV files are **required to reproduce the analysis** and are included in the `data/` folder so anyone can run the notebook immediately. They belong to a simulated (fictional) telecom case study and are shared here for educational use.

---

## 🛠 Tech Stack

| Category | Tools |
|----------|-------|
| Language / Environment | Python, Jupyter Notebook |
| Data | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Clustering utilities | SciPy (`scipy.cluster.hierarchy` for dendrograms) |
| Association rules | MLxtend (Apriori) |

---

## 📊 Results & Key Findings

*All numbers below are taken from the notebook's outputs.*

### 🔎 EDA (Part 1)
- **25.97%** of the 3,000 cleaned customers churned.
- Churn by contract: **Monthly 41.12%**, 1-Year 13.66%, 2-Year 4.43%.
- Churn by plan: Basic 12.93%, Standard 23.71%, **Premium 54.59%**.
- Churn rises with late payments (0 → 19.50%, 3 → 51.04%) and support calls (0 → 18.84%).
- Median tenure: churned ≈ 10 months vs retained ≈ 21 months.
- Data usage ↔ monthly bill correlation: **0.65**.

### 💰 Monthly Bill Regression (Part 2)

| Model | MAE (EGP) | RMSE (EGP) | R² |
|-------|----------:|-----------:|---:|
| Simple LR (`data_usage_gb` only) | 104.50 | 131.56 | 0.5002 |
| **Multiple LR** | **36.37** | **48.52** | **0.9320** |

Premium plan ≈ **+435.81 EGP** and Standard ≈ **+156.54 EGP** vs Basic; home internet ≈ +26.23 EGP. *(Conditional model coefficients — not causal price effects.)*

### 🚨 Churn Classification — baselines (Part 3, test split)

| Model | Accuracy | Precision | Recall | F1 |
|-------|---------:|----------:|-------:|---:|
| **Logistic Regression** | 0.8533 | 0.7537 | 0.6474 | **0.6966** |
| SVM | **0.8567** | 0.7966 | 0.6026 | 0.6861 |
| Random Forest | 0.8467 | **0.8077** | 0.5385 | 0.6462 |
| XGBoost | 0.8333 | 0.7258 | 0.5769 | 0.6429 |
| Naive Bayes | 0.8233 | 0.6866 | 0.5897 | 0.6345 |
| Decision Tree | 0.7850 | 0.5818 | 0.6154 | 0.5981 |
| KNN | 0.8017 | 0.6581 | 0.4936 | 0.5641 |

A "predict nobody churns" baseline scores ≈ 74.03% accuracy with **zero recall** — which is why accuracy alone is misleading here.

**Estimated business cost** (assumptions from the brief: losing a customer = 1,500 EGP, retention offer = 200 EGP): Logistic Regression 109,300 · SVM 116,600 · Random Forest 128,800 EGP.
**Top signals:** contract structure, billing level and tenure (Random Forest: tenure, monthly bill, monthly contract, data usage, voice minutes).

### 🎛 Cross-Validation & Tuning (Part 4)
- Stratified 5-fold baseline CV F1: **Logistic Regression 0.7168 ± 0.0162** (best mean).
- GridSearchCV (Decision Tree, 80 combos): best CV F1 **0.6628**.
- RandomizedSearchCV (Random Forest, 30 combos): best CV F1 **0.7096**.
- **Tuned Random Forest (test split):** Accuracy 84.33% · Precision 67.82% · **Recall 75.64%** · F1 71.52% — TN 388 / FP 56 / FN 38 / TP 118 → estimated cost **91,800 EGP**.

### 👥 Segmentation (Part 5)
K-Means with **k = 5** (Elbow supports 5; silhouette ≈ 0.553 at k=5 vs ≈ 0.556 at k=6):

| Segment | Customers | Profile |
|---------|----------:|---------|
| Heavy Digital Users | 525 | High data, streaming, gaming, many apps |
| Light Users | 454 | Lowest data usage, few apps |
| Social & Voice Users | 565 | High social-media hours, ~6 calls/day |
| International Travelers | 418 | International calls and roaming stand out |
| Extreme Power Users | 38 | Very high data (~7,489 MB/day) and night usage |

- **Ward HAC vs K-Means:** ARI **0.9985** (near-identical); average linkage ARI 0.3067 (less useful).
- **DBSCAN** (`eps=1.5`, `min_samples=5`): 4 clusters + **41 noise points** (2.05%).
- **PCA:** 5 components keep **92.42%** of variance (first two: 73.23%); K-Means on PCA gives ARI 1.0 vs the original.

### 🛒 Association Rules (Part 6)
13 services, 4,500 baskets, Apriori `min_support=0.10`, rule `min_confidence=0.50`. Top services: Mobile Data Pack (51.96%), Home Internet (38.64%), Router Upgrade (32.36%), Extra Minutes (32.36%), Streaming Bundle (26.93%).

| Rule | Support | Confidence | Lift |
|------|--------:|-----------:|-----:|
| Cloud Storage → Streaming Bundle | 12.22% | 73.53% | 2.73 |
| Landline → Home Internet | 12.58% | 93.09% | 2.41 |
| Home Internet → Router Upgrade | 30.11% | 77.92% | 2.41 |

### 🔗 Segments × Churn (Part 7)
Only the **2,000 customers with usage data** were used. Churn rate by segment: Extreme Power Users 36.84% (n=38) · Social & Voice 26.55% · Heavy Digital 26.29% · Light 24.23% · International Travelers 22.73%.
Adding `Cluster` to Logistic Regression moved F1 from **0.6429 → 0.6432** — negligible. Segments were more useful for **profiling and targeted offers** than for improving prediction.

### 🧭 Business Recommendations (Part 8)
- **Retention:** pilot a workflow prioritising monthly-contract, early-tenure and high-support-call customers; use scores to prioritise human review.
- **Billing:** use the multiple-regression model as a baseline for billing estimation; monitor errors per plan.
- **Segments:** run segment-specific offers; treat the 38-customer Extreme Power Users group as a monitored pilot.
- **Bundles:** A/B-test the three bundles above against a control group.

---

## ⚠️ Limitations & Honest Notes
- The usage data covers only 2,000 of 3,000 customers.
- The churn test split was reused for baseline and tuned evaluations, so scores are **exploratory**, not a pristine final estimate.
- Baseline Logistic Regression has a higher mean CV F1 (0.7168) than the tuned Random Forest (0.7096); Random Forest is a high-recall *candidate*, not a proven winner.
- Business costs are assumptions from the project brief; feature importance and association rules are **not causal**.
- Apriori used `min_support=0.10` (stricter than the ~0.03 suggested in the brief).
- Search runtimes for Grid/Randomized search were not measured.

---

## 📁 Repository Layout

```
telecom-customer-intelligence-ML-/
├── Telecom_Customer_Intelligence.ipynb
├── data/                  # customers.csv, usage_behavior.csv, service_transactions.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## ▶️ How to Run

```bash
git clone https://github.com/kerolosmohebshaker/telecom-customer-intelligence-ML-.git
cd telecom-customer-intelligence-ML-
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Telecom_Customer_Intelligence.ipynb
```

> The notebook looks for data in `data/`, next to the notebook, or in `/kaggle/input`. `random_state=42` is used for reproducibility.

## 👤 Author

**[kerolosmohebshaker](https://github.com/kerolosmohebshaker)** — feel free to open an issue or reach out on GitHub.

## 📄 License
Add a license of your choice (e.g. MIT) before publishing. Dataset rights remain with their original owner.
