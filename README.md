# Credit Card Fraud Detection

This project walks through building and evaluating machine learning models to detect credit card fraud on a heavily imbalanced real-world dataset. The goal is to show the full workflow end-to-end, not just to hit a single metric.

---

## What this project does

- Uses the popular Kaggle *Credit Card Fraud Detection* dataset (284,807 transactions, 492 labeled as fraud).
- Explores the data, with a focus on:
  - How extreme the class imbalance is.
  - How transaction `Amount`, `Time`, and anonymized PCA features relate to fraud.
- Trains:
  - A baseline **Logistic Regression** model with class weights.
  - A **Random Forest** trained on a downsampled dataset to better handle the imbalance.
  - (Optional) Logistic Regression with **SMOTE** oversampling for comparison.
- Evaluates models with fraud-focused metrics:
  - ROC-AUC and Precision–Recall AUC.
  - Confusion matrices and classification reports.
  - Threshold tuning to trade off recall vs false alarms.

The notebook is meant to be readable start-to-finish, with short explanations before each block of code.

---

## Dataset

- **Source**: Kaggle – *Credit Card Fraud Detection* (European card transactions, 2013).
- **Rows**: 284,807 transactions.
- **Fraud cases**: 492 transactions labeled as fraud (`Class = 1`).
- **Features**:  
  - `Time`: seconds elapsed between each transaction and the first transaction in the dataset.
  - `Amount`: transaction amount.
  - `V1`–`V28`: PCA-transformed components of the original features, used to anonymize sensitive information.
  - `Class`: target label (0 = non-fraud, 1 = fraud).

Because the data is so imbalanced, a model that predicts non-fraud for everything looks accurate on paper but is useless in practice.

---

## Workflow

The notebook is organized into a few clear sections:

### 1. Problem setup and data loading

- Load the CSV into a DataFrame.
- Quick sanity checks: shape, dtypes, missing values, and class counts.

### 2. Exploratory data analysis (EDA)

- Summary stats for all features.
- Class distribution plots to show how rare fraud is.
- Histograms/KDE plots for `Amount` and `Time` by class.
- Correlation analysis to see which components are most associated with fraud.

### 3. Train–test split and scaling

- Stratified train–test split to keep the same fraud ratio in both sets.
- Standardization of features for models like Logistic Regression.

### 4. Baseline model: Logistic Regression

- Logistic Regression with `class_weight="balanced"`.
- Evaluation with ROC-AUC, Precision–Recall curves, confusion matrix, and classification report.

### 5. Handling class imbalance

- Downsampling the non-fraud class in the training set to create a more balanced subset.
- (Optional) SMOTE oversampling to synthetically increase the minority class.

### 6. Tree-based model: Random Forest

- Random Forest trained on the downsampled data.
- Evaluation using the same metrics as the baseline for a fair comparison.
- Feature importance plot to see which components and features matter most.

### 7. Threshold tuning

- Move away from the default 0.5 probability threshold.
- Check how different thresholds change:
  - True positives (caught frauds).
  - False positives (legit transactions flagged).
  - Precision, recall, and F1 for the fraud class.
- Plot precision and recall versus threshold to visualize the trade-off.

### 8. Wrap-up

- Compare models on ROC-AUC and PR-AUC.
- Discuss when you might prefer the simpler linear model vs the Random Forest.
- Note possible next steps (stronger ensembles, cost-sensitive training, deployment).

---

## Key takeaways

- Class imbalance is the core challenge here; accuracy is not a useful metric on its own.
- A tuned Logistic Regression already provides a decent baseline with good ranking ability, especially when using class weights.
- Random Forest on rebalanced data often boosts recall on fraud cases and improves Precision–Recall AUC, at the cost of more false positives.
- Threshold tuning is not an afterthought—it is how you align a model with real-world costs and workflows (for example, analyst review queues).

---

## How to run this

1. Clone the repo:

   ```bash
   git clone https://github.com/manrajgaday/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
