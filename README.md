# ML Capstone Project — CapCut AI Feature Adoption Prediction (Enterprise Simulation)

## Overview

This project simulates a real-world enterprise machine learning workflow for **CapCut**, the video editing app. CapCut offers a wide range of AI-powered editing tools (auto captions, background removal, smart reframe, script-to-video, AI voice/avatar, translation, upscaling) split across a **Free tier** (limited access) and a **Pro subscription** (full access). Despite this tiered rollout, there is no systematic way to identify which users are likely to become genuine **AI Power Users** versus remain **Basic Editors** — limiting the Product and Growth teams' ability to run targeted onboarding, feature education, and Pro-conversion strategies.

This project builds a full, documented ML pipeline — from a Business Requirement Document through data generation, cleaning, EDA, modeling, and business insights — to solve that problem.

**Objective:** Classify a CapCut user as a **Basic Editor** or an **AI Power User** based on demographics, editing behavior, subscription tier, and AI-feature usage — and identify the key factors driving that classification.

---

## Problem Statement

CapCut's Product and Growth teams currently have no systematic way to identify:
1. Which users are likely to become genuine AI Power Users versus remain Basic Editors
2. Which Free users are strong candidates for Pro conversion
3. Which Pro subscribers may be underutilizing the AI features they are paying for

This project builds a predictive system to classify users and surface actionable insight for all three questions.

---

## Dataset

The dataset is **synthetically generated** (25,000 rows × 27 columns), since CapCut does not publish user-level feature-usage data publicly. Distributions were calibrated using publicly available research on CapCut's demographics, feature popularity, and subscription/pricing structure (including exclusion of countries where CapCut is officially banned, e.g. India and Afghanistan).

**Column groups:**
- **Demographics:** Age, Gender, Country, Occupation
- **Behavioral:** Platform, Account_Type (Free/Pro), Editing_Frequency, Avg_Video_Length_Min, Content_Purpose
- **Core Tool Usage (Yes/No):** Trim/Split, Transitions, Manual Text, Keyframes, Manual Color Correction, Green Screen
- **AI Tool Usage (tiered):** 8 tools, each recorded as Not Used / Free Tier / Pro Tier
- **Derived Features:** `AI_Feature_Count` (breadth, 0–8), `AI_Pro_Depth_Score` (depth, 0–16)
- **Target:** `User_Type` (Basic Editor / AI Power User)

Realistic messiness was deliberately injected — missing values, disguised placeholder nulls, duplicate rows, inconsistent text formatting, and outliers — to simulate a genuine data cleaning workflow.

---

## Project Structure

```
├── doc/
│   ├── BRD_CapCut_AI_Feature_Adoption_Prediction_System.docx
│   ├── Data_Understanding_Document.docx
│   ├── Feature_Engineering_Document.docx
│   ├── Model_Development_Document.docx
│   ├── Model_Evaluation_Report.docx
│   ├── Insights_and_Recommendations_Document.docx
│   └── CapCut_AI_Adoption_Capstone.pptx
├── capcut_ai_adoption_dataset.csv
├── ml_capstone_capcut_ai_adoption.ipynb
└── README.md
```
---

## Approach

1. **Business Requirement Document (BRD)** — defined problem, scope, stakeholders, data description, functional/non-functional requirements, assumptions, risks, and success criteria (F1-Score ≥ 0.70)
2. **Data Understanding** — shape, structure, dtypes, initial quality check
3. **Data Cleaning** — handled disguised placeholder values, missing values (mean for continuous, mode for categorical), duplicate rows, inconsistent text formatting, and outliers (IQR method — deliberately excluding `AI_Feature_Count`/`AI_Pro_Depth_Score`, since extreme values there represent genuine heavy AI usage, not errors)
4. **Feature Engineering** — Label Encoding (binary columns), manual mapping (Account_Type, target), Ordinal Encoding (Editing_Frequency, AI-tier columns — all have natural order), One-Hot Encoding (nominal columns); feature scaling via `StandardScaler`
5. **EDA** — univariate and bivariate analysis, confirming class imbalance (~74% Basic Editor / ~26% AI Power User) and validating that `Account_Type` strongly relates to `User_Type`
6. **Model Development** — trained and compared 5 classifiers (Logistic Regression, Decision Tree, Random Forest, KNN, Naive Bayes) using **5-Fold Stratified Cross-Validation**, with `class_weight='balanced'` applied where supported to address class imbalance
7. **Model Evaluation** — selected the best model by F1-Score, validated performance on a held-out test set, analyzed the confusion matrix
8. **Model Interpretation** — examined Logistic Regression coefficients to identify the strongest positive/negative drivers of AI Power User status
9. **Business Insights** — translated model findings into recommendations for onboarding, Pro-conversion targeting, and churn-risk identification
10. **New User Prediction** — validated the trained model on brand-new, unseen synthetic user profiles

---

## Results

| Metric | Cross-Validation (5-Fold Mean) | Test Set |
|---|---|---|
| F1-Score | 0.7351 | **0.7366** |

**Best Model:** Logistic Regression (`class_weight='balanced'`)

**BRD Target:** F1-Score ≥ 0.70 → ✅ **Met**

The close alignment between cross-validation and test F1-Score indicates the model generalizes well rather than overfitting.

**Confusion Matrix (Test Set):**

| | Predicted: Basic Editor | Predicted: AI Power User |
|---|---|---|
| **Actual: Basic Editor** | 2,895 | 713 |
| **Actual: AI Power User** | 103 | 1,141 |

- Recall ≈ 0.917 — the model catches ~92% of actual AI Power Users
- Precision ≈ 0.615 — about 62% of flagged users are true positives

This Recall-favoring trade-off (via class balancing) is intentional: missing a genuine AI Power User is more costly to the business than occasionally flagging a Basic Editor.

---

## Key Business Insights

- **`Account_Type` (Free vs. Pro)** and **individual AI-tool tier usage** are the most actionable behavioral drivers of AI adoption.
- **`AI_Pro_Depth_Score`** is the single strongest statistical predictor, but is self-referential (a summary of AI usage itself) rather than a novel, actionable insight.
- The model's predicted probabilities can be used to **rank Free users by Pro-conversion likelihood** and to **flag Pro subscribers who behave like Basic Editors** (a churn-risk / underutilization signal).

Full reasoning and recommendations are documented in `doc/Insights_and_Recommendations_Document.docx`.

---

## Limitations

- The dataset is synthetic; while calibrated against real published statistics, it does not reflect actual CapCut user behavior and should not drive real business decisions without validation against real usage data.
- Precision (~0.62) means roughly 1 in 3 users flagged as "AI Power User" will be a false positive — targeting strategies built on model output should account for this margin.
- The project simplifies CapCut's real-world pricing structure to a two-tier (Free/Pro) model for scope reasons; actual regional pricing may include additional tiers.

---

## Tech Stack

- Python (pandas, numpy)
- scikit-learn (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier, KNeighborsClassifier, GaussianNB, StratifiedKFold, cross_validate)
- matplotlib, seaborn
- Jupyter / Google Colab

---

## How to Run

1. Clone the repository
2. Install dependencies: `pip install pandas numpy scikit-learn matplotlib seaborn`
3. Open `notebook/ml_capstone_capcut_ai_adoption.ipynb` (or run the equivalent `.py` script)
4. Ensure `data/capcut_ai_adoption_dataset.csv` is in the working directory
5. Run all cells top to bottom

---

## Deliverables

- [x] Business Requirement Document
- [x] Data Understanding Document
- [x] Feature Engineering Document
- [x] Model Development Document
- [x] Model Evaluation Report
- [x] Insights & Recommendations Document
- [x] ML Capstone Notebook
- [x] Final Presentation (PPT)

---

## Disclaimer

This is an educational capstone project. The dataset is synthetically generated and does not represent real CapCut user data. All findings and recommendations are illustrative of an ML workflow and should not be interpreted as actual business intelligence about CapCut or its users.
