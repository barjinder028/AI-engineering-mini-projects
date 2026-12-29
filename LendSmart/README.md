# Loan Approval Prediction

An end-to-end machine learning project that explores applicant and loan data, prepares mixed numerical and categorical features, and compares three classifiers for predicting loan approval.

## Project highlights

- Explores approval balance, applicant attributes, income, credit scores, and feature relationships.
- Engineers total household income and a loan-to-income ratio from the available financial fields.
- Handles missing values and categorical features inside reusable scikit-learn preprocessing pipelines.
- Compares **K-Nearest Neighbors (KNN)**, **Logistic Regression**, and **Gaussian Naive Bayes**.
- Tunes model hyperparameters with stratified cross-validation and evaluates the selected models on a held-out test set.
- Reports precision, recall, F1-score, accuracy, and confusion matrices, with attention to the minority approval class.

## Repository contents

| File | Description |
| --- | --- |
| [`loan_approval.ipynb`](loan_approval.ipynb) | Guided analysis, preprocessing, model tuning, and evaluation |
| [`loan_approval_data.csv`](loan_approval_data.csv) | Applicant and loan records used by the notebook |
| [`requirements.txt`](requirements.txt) | Python packages needed to run the notebook |

## Run the project

Use Python 3.9 or newer. From the repository root, create an environment and install the dependencies:

```bash
python -m venv .venv
```

Activate it, then install the packages:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook loan_approval.ipynb
```

Run the notebook cells from top to bottom. Keep the CSV in the repository root so the notebook can load it with its relative path.

## Workflow

1. Inspect the data, missingness, and target distribution.
2. Explore how selected applicant and loan attributes relate to approval.
3. Separate the target from the predictors and reserve a stratified test split.
4. Engineer total household income and loan-to-income ratio; impute missing values, scale numeric features, and one-hot encode categorical features within model pipelines. Fitting preprocessing only on training folds helps prevent data leakage.
5. Use stratified cross-validation to tune each classifier on the training split.
6. Compare the best cross-validated estimators on the untouched test split using precision, recall, F1-score, accuracy, and confusion matrices.

## Dataset notes

The CSV contains 1,000 records and 20 columns, including applicant attributes, loan details, and `Loan_Approved`. The notebook excludes records with a missing target because there is no known outcome to learn or evaluate. `Applicant_ID` is excluded from the predictors. Remaining missing predictor values are imputed as part of each model pipeline.

## Evaluation

The approval classes are not evenly represented, so accuracy alone can hide weak performance on approved applications. The notebook prints a classification report and confusion matrix for each tuned model; compare the positive-class precision, recall, and F1-score alongside the cross-validation results.

### Saved-run observations

After excluding 50 records with unknown outcomes, the notebook uses 950 labeled rows: 652 not approved and 298 approved. Logistic Regression had the best five-fold cross-validation F1 (0.791) and the best test F1 for approvals (0.803), with 0.883 recall and 0.736 precision. Gaussian Naive Bayes had the highest test accuracy (0.874), while KNN made fewer false approvals but missed more approved cases. The confusion matrices show these trade-offs directly. The figures describe one split of this educational dataset and are not recommendations for lending decisions.

## Scope

This is an educational prediction project using the included dataset. Its predictions are not a basis for real lending decisions. A real approval system would require appropriate data governance, fairness assessment, calibration, monitoring, and review against applicable requirements.
