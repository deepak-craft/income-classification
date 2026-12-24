"""Load the trained Income Classification pipeline and predict one sample."""

from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "income_model.joblib"


def build_sample() -> pd.DataFrame:
    """Create one sample row matching the dataset's 14 feature columns."""
    return pd.DataFrame(
        [
            {
                "age": 30,
                "workclass": "Private",
                "fnlwgt": 150000,
                "education": "Bachelors",
                "education_num": 13,
                "marital_status": "Never-married",
                "occupation": "Prof-specialty",
                "relationship": "Not-in-family",
                "race": "White",
                "sex": "Male",
                "capital_gain": 0,
                "capital_loss": 0,
                "hours_per_week": 40,
                "native_country": "United-States",
            }
        ]
    )


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved model not found at {MODEL_PATH}. "
            "Run `python train_model.py` first to train and save the model."
        )

    model = joblib.load(MODEL_PATH)
    sample = build_sample()

    # Apply the same stateless whitespace cleanup used during training.
    text_columns = sample.select_dtypes(include=["object", "string"]).columns
    for col in text_columns:
        mask = sample[col].notna()
        sample.loc[mask, col] = sample.loc[mask, col].astype(str).str.strip()

    # Verify the sample includes all expected feature columns.
    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
        missing_cols = [col for col in expected_cols if col not in sample.columns]
        if missing_cols:
            raise ValueError(f"Sample is missing required columns: {missing_cols}")
        sample = sample[expected_cols]

    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]

    print("Sample Input:")
    for col, value in sample.iloc[0].items():
        print(f"  {col}: {value}")

    print("\nPrediction Result:")
    print(f"  Predicted income category: {prediction}")
    print("  Class probabilities:")
    for label, prob in zip(model.classes_, probabilities):
        print(f"    {label}: {prob:.2%}")

    print(
        "\nNote: Educational demo only; the Adult Income dataset may contain "
        "historical bias and must not be used for real-world financial decisions."
    )


if __name__ == "__main__":
    main()
