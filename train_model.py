"""Train an Income Classification model using the cleaned Adult Income dataset.

This script:
1. Loads `data/adult_cleaned.csv` and cleans target labels.
2. Splits the dataset into training and test sets BEFORE fitting any preprocessing
   to prevent data leakage.
3. Builds a scikit-learn Pipeline with ColumnTransformer:
   - Numerical features: median imputation + standard scaling
   - Categorical features: most-frequent imputation + one-hot encoding
4. Trains a Logistic Regression classifier on the training set only.
5. Evaluates accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
6. Saves:
   - Trained pipeline to `income_model.joblib`
   - Evaluation summary to `reports/metrics.txt`
   - Confusion matrix plot to `reports/confusion_matrix.png`
"""

from pathlib import Path

import joblib
import matplotlib

# Use a non-interactive backend so plotting works in terminals and CI environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Paths relative to this script so it works regardless of the current directory.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "adult_cleaned.csv"
REPORTS_DIR = BASE_DIR / "reports"
METRICS_PATH = REPORTS_DIR / "metrics.txt"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
MODEL_PATH = BASE_DIR / "income_model.joblib"

TARGET_COLUMN = "income"
NEGATIVE_CLASS = "<=50K"
POSITIVE_CLASS = ">50K"
EXPECTED_CLASSES = [NEGATIVE_CLASS, POSITIVE_CLASS]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_and_validate_data(data_path: Path) -> tuple[pd.DataFrame, pd.Series, int]:
    """Load the dataset, standardize string formatting, and validate target labels."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. "
            "Place `adult_cleaned.csv` inside the `data/` folder before training."
        )

    df = pd.read_csv(data_path)
    df.columns = df.columns.str.strip()

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET_COLUMN}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    # Remove rows with missing target values rather than fabricating labels.
    missing_target_count = int(df[TARGET_COLUMN].isna().sum())
    if missing_target_count > 0:
        df = df.dropna(subset=[TARGET_COLUMN]).copy()

    # Standardize target labels (handles extra whitespace or trailing periods).
    y = df[TARGET_COLUMN].astype(str).str.strip().str.rstrip(".")
    invalid_labels = sorted(set(y.unique()) - set(EXPECTED_CLASSES))
    if invalid_labels:
        raise ValueError(
            f"Unexpected target labels found in '{TARGET_COLUMN}': {invalid_labels}. "
            f"Expected only: {EXPECTED_CLASSES}"
        )

    X = df.drop(columns=[TARGET_COLUMN]).copy()

    # Stateless whitespace cleanup on text features (does not use dataset statistics).
    text_columns = X.select_dtypes(include=["object", "string"]).columns
    for col in text_columns:
        mask = X[col].notna()
        X.loc[mask, col] = X.loc[mask, col].astype(str).str.strip()

    return X, y, missing_target_count


def build_pipeline(numeric_features: list[str], categorical_features: list[str]) -> Pipeline:
    """Create the preprocessing + Logistic Regression pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )
    return model


def save_confusion_matrix_plot(cm, output_path: Path) -> None:
    """Generate and save a clear confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=EXPECTED_CLASSES)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title("Income Classification - Confusion Matrix\n(Logistic Regression)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate data
    X, y, dropped_target_rows = load_and_validate_data(DATA_PATH)
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    missing_feature_cells = int(X.isna().sum().sum())

    # 2. Split data BEFORE fitting preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 3. Naive majority-class baseline for context
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_accuracy = accuracy_score(y_test, baseline.predict(X_test))

    # 4. Build and train the full pipeline on training data ONLY
    model = build_pipeline(numeric_features, categorical_features)
    model.fit(X_train, y_train)

    # 5. Evaluate on the unseen test set
    y_pred = model.predict(X_test)
    positive_index = list(model.classes_).index(POSITIVE_CLASS)
    y_prob = model.predict_proba(X_test)[:, positive_index]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label=POSITIVE_CLASS)
    recall = recall_score(y_test, y_pred, pos_label=POSITIVE_CLASS)
    f1 = f1_score(y_test, y_pred, pos_label=POSITIVE_CLASS)
    roc_auc = roc_auc_score((y_test == POSITIVE_CLASS).astype(int), y_prob)

    cm = confusion_matrix(y_test, y_pred, labels=EXPECTED_CLASSES)
    tn, fp, fn, tp = cm.ravel()
    class_report = classification_report(
        y_test, y_pred, labels=EXPECTED_CLASSES, digits=4
    )

    # 6. Save artifacts
    save_confusion_matrix_plot(cm, CONFUSION_MATRIX_PATH)
    joblib.dump(model, MODEL_PATH)

    class_counts = y.value_counts()
    report_lines = [
        "Income Classification - Evaluation Report",
        "=========================================",
        f"Dataset: {DATA_PATH.name}",
        f"Total rows used: {len(X):,}",
        f"Rows dropped for missing target: {dropped_target_rows}",
        f"Missing feature cells (handled via pipeline imputer): {missing_feature_cells}",
        f"Number of feature columns: {X.shape[1]}",
        f"Numerical features ({len(numeric_features)}): {', '.join(numeric_features)}",
        f"Categorical features ({len(categorical_features)}): {', '.join(categorical_features)}",
        "",
        "Target Distribution",
        "-------------------",
        f"{NEGATIVE_CLASS}: {class_counts.get(NEGATIVE_CLASS, 0):,} ({class_counts.get(NEGATIVE_CLASS, 0) / len(y):.2%})",
        f"{POSITIVE_CLASS}:  {class_counts.get(POSITIVE_CLASS, 0):,} ({class_counts.get(POSITIVE_CLASS, 0) / len(y):.2%})",
        "",
        "Train/Test Split (stratified, before preprocessing)",
        "---------------------------------------------------",
        f"Training samples: {len(X_train):,}",
        f"Test samples:     {len(X_test):,}",
        f"Test size ratio:  {TEST_SIZE}",
        f"Random state:     {RANDOM_STATE}",
        "",
        "Model & Metrics (Positive class: '>50K')",
        "----------------------------------------",
        "Model: Logistic Regression (max_iter=1000) inside scikit-learn Pipeline",
        f"Majority-Class Baseline Accuracy: {baseline_accuracy:.4f}",
        f"Accuracy:  {accuracy:.4f}",
        f"Precision: {precision:.4f}",
        f"Recall:    {recall:.4f}",
        f"F1-score:  {f1:.4f}",
        f"ROC-AUC:   {roc_auc:.4f}",
        "",
        "Confusion Matrix (rows = True, cols = Predicted)",
        "------------------------------------------------",
        f"Labels: {EXPECTED_CLASSES}",
        f"True Negatives  (<=50K predicted <=50K): {tn}",
        f"False Positives (<=50K predicted  >50K): {fp}",
        f"False Negatives ( >50K predicted <=50K): {fn}",
        f"True Positives  ( >50K predicted  >50K): {tp}",
        "",
        "Detailed Classification Report",
        "------------------------------",
        class_report.strip(),
        "",
        "Disclaimer",
        "----------",
        "The UCI Adult Income dataset is from the 1994 US Census and may contain",
        "historical socioeconomic, gender, and racial bias. Predictions are strictly",
        "for educational and portfolio demonstration purposes only.",
    ]

    metrics_text = "\n".join(report_lines) + "\n"
    METRICS_PATH.write_text(metrics_text, encoding="utf-8")

    print(metrics_text)
    print(f"Saved model to:            {MODEL_PATH}")
    print(f"Saved metrics report to:   {METRICS_PATH}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
