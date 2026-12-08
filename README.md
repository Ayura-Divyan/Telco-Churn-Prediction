# Telco Customer Churn Prediction

CM2604 machine-learning coursework comparing K-Nearest Neighbors (KNN),
Logistic Regression, and Random Forest classifiers on the IBM Telco Customer
Churn dataset.

## Setup

Use Python 3.10 or later and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Obtain the Telco Customer Churn CSV separately and run the evaluation from the
repository root:

```bash
python churn_prediction.py --data /path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The CSV must include a `Churn` column containing `Yes` and `No`. `customerID`
is excluded, and blank or non-numeric `TotalCharges` values are treated as
missing. Numeric features are median-imputed and standardized; categorical
features are imputed and one-hot encoded. Preprocessing is fitted on training
data only. All three models use the same stratified 80/20 split. Optional
`--test-size` and `--random-state` arguments customize that split.

The output compares accuracy, precision, recall, F1, and ROC-AUC. Since churn
recall and F1 help assess detection of customers likely to leave, consider
these alongside accuracy when choosing a model.

## Tests

```bash
python -m unittest
```
