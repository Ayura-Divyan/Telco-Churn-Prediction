"""Compare common classifiers on a Telco customer churn CSV."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate a Telco churn CSV with a Yes/No ``Churn`` column."""
    data = pd.read_csv(path)
    if "Churn" not in data.columns:
        raise ValueError("Dataset must contain a 'Churn' target column.")

    data = data.dropna(subset=["Churn"]).copy()
    targets = data.pop("Churn").astype("string").str.strip().str.lower()
    target_mapping = {"no": 0, "yes": 1}
    invalid_targets = sorted(set(targets.dropna()) - target_mapping.keys())
    if invalid_targets:
        raise ValueError(
            "The 'Churn' column must contain only Yes/No values; "
            f"found: {', '.join(invalid_targets)}."
        )
    targets = targets.map(target_mapping).astype("int64")

    data = data.drop(columns=["customerID"], errors="ignore")
    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    if data.empty or data.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature and one labeled row.")
    if targets.value_counts().min() < 2:
        raise ValueError("Each Churn class must have at least two rows for a stratified split.")
    return data, targets


def evaluate_models(
    features: pd.DataFrame,
    targets: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Train and evaluate the three classifiers using the same stratified split."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=test_size,
        random_state=random_state,
        stratify=targets,
    )
    numeric_features = x_train.select_dtypes(include="number").columns
    categorical_features = x_train.columns.difference(numeric_features)
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    classifiers = {
        "KNN": KNeighborsClassifier(n_neighbors=min(5, len(x_train))),
        "Logistic Regression": LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, class_weight="balanced"
        ),
    }
    results = {}
    for name, classifier in classifiers.items():
        model = Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]
        results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Telco churn classification models.")
    parser.add_argument("--data", required=True, type=Path, help="Path to the Telco churn CSV.")
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Test split fraction (default: 0.2)."
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42).")
    args = parser.parse_args()

    features, targets = load_dataset(args.data)
    results = evaluate_models(features, targets, args.test_size, args.random_state)
    print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>9} {'F1':>9} {'ROC-AUC':>9}")
    for name, scores in results.items():
        print(
            f"{name:<22} "
            f"{scores['accuracy']:>9.3f} {scores['precision']:>10.3f} "
            f"{scores['recall']:>9.3f} {scores['f1']:>9.3f} {scores['roc_auc']:>9.3f}"
        )


if __name__ == "__main__":
    main()
