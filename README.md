# Income Classification (ML Internship — Task 2)

A beginner-friendly, end-to-end **Income Classification** machine learning project built with **scikit-learn**. It predicts whether an individual's annual income exceeds **$50K** (`>50K`) or is at most **$50K** (`<=50K`) using the cleaned UCI Adult Income dataset.

> **Educational & Fairness Disclaimer:** The UCI Adult Income dataset is derived from the 1994 US Census and may contain historical socioeconomic, gender, and racial biases. This project and its predictions are strictly for **educational and portfolio demonstration purposes only** and must not be used for real-world financial, hiring, lending, or policy decisions.

---

## Project Objective

Build a clean, reproducible binary classification pipeline that:
- Loads and validates the cleaned Adult Income dataset.
- Prevents **data leakage** by splitting training and test sets before fitting any preprocessing steps.
- Trains a **Logistic Regression** classifier inside a single scikit-learn `Pipeline`.
- Evaluates the model using standard classification metrics and a confusion matrix visualization.
- Saves the trained pipeline and provides a standalone script to run predictions on new sample data.

---

## Dataset Details

- **File:** `data/adult_cleaned.csv`
- **Rows:** `32,537` (0 duplicate rows, 0 missing/null values, 0 `?` markers)
- **Total Columns:** `15` (`14` input features + `1` target column)
- **Target Column:** `income`
  - `<=50K`: `24,698` rows (`75.91%`)
  - `>50K`: `7,839` rows (`24.09%`)
- **Note on Categories:** Missing values in the original raw Adult dataset were previously standardized as `"Unknown"` in `workclass`, `occupation`, and `native_country` in `adult_cleaned.csv`.
- **Feature Columns:**
  - **Numerical (6):** `age`, `fnlwgt`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`
  - **Categorical (8):** `workclass`, `education`, `marital_status`, `occupation`, `relationship`, `race`, `sex`, `native_country`

---

## Methodology

1. **Data Loading & Validation (`train_model.py`)**
   - Strips extra whitespace from column names and text features.
   - Standardizes target labels by stripping whitespace and trailing periods (`.`) and verifies that only `<=50K` and `>50K` are present.
   - Drops any rows with missing target labels instead of fabricating values (0 rows dropped on this dataset).
2. **Train/Test Split (Before Preprocessing)**
   - Uses a stratified `80% / 20%` split (`random_state=42`):
     - Training set: `26,029` rows
     - Test set: `6,508` rows
   - Splitting before fitting scalers, imputers, or encoders prevents **data leakage**.
3. **Preprocessing Pipeline (`ColumnTransformer`)**
   - **Numerical features:** `SimpleImputer(strategy="median")` → `StandardScaler()`
   - **Categorical features:** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
   - Even though `adult_cleaned.csv` currently has no nulls, keeping imputers makes the pipeline resilient to missing values during future inference.
4. **Model Training**
   - **Classifier:** `LogisticRegression(max_iter=1000, random_state=42)` fitted **only** on the training set.
   - Compared against a naive majority-class `DummyClassifier` baseline (`75.91%` accuracy).
5. **Artifacts Saved**
   - `income_model.joblib` — complete fitted preprocessing + classifier pipeline (ignored by Git).
   - `reports/metrics.txt` — detailed evaluation summary.
   - `reports/confusion_matrix.png` — confusion matrix visualization.

---

## Evaluation Results

Metrics computed on the held-out test set (`6,508` samples), with `>50K` as the positive class:

| Metric | Value |
| --- | --- |
| Majority-Class Baseline Accuracy | `0.7591` |
| **Accuracy** | **`0.8579`** |
| **Precision (`>50K`)** | **`0.7426`** |
| **Recall (`>50K`)** | **`0.6276`** |
| **F1-score (`>50K`)** | **`0.6803`** |
| **ROC-AUC** | **`0.9115`** |

### Per-Class Classification Report

| Class | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| `<=50K` | `0.8873` | `0.9310` | `0.9086` | `4940` |
| `>50K` | `0.7426` | `0.6276` | `0.6803` | `1568` |
| **Weighted Avg** | `0.8525` | `0.8579` | `0.8536` | `6508` |
| **Macro Avg** | `0.8150` | `0.7793` | `0.7944` | `6508` |

### Confusion Matrix

| True \ Predicted | Predicted `<=50K` | Predicted `>50K` |
| --- | ---: | ---: |
| **True `<=50K`** | `4599` (TN) | `341` (FP) |
| **True `>50K`** | `584` (FN) | `984` (TP) |

![Confusion Matrix](reports/confusion_matrix.png)

Full output is saved in [`reports/metrics.txt`](reports/metrics.txt).

---

## Project Structure

```text
Income-Classification/
├── data/
│   └── adult_cleaned.csv          # Cleaned dataset (input)
├── reports/
│   ├── confusion_matrix.png       # Saved confusion matrix plot
│   └── metrics.txt                # Saved evaluation report
├── .gitignore                     # Ignores .venv, cache files, and .joblib models
├── income_model.joblib            # Generated trained pipeline (gitignored)
├── predict.py                     # Runs inference on one sample record
├── README.md                      # Project documentation
├── requirements.txt               # Direct Python dependencies
└── train_model.py                 # Trains, evaluates, and saves the ML pipeline
```

---

## Setup Instructions

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Commands to Run

### Train and evaluate the model

```bash
python train_model.py
```

This generates `income_model.joblib`, `reports/metrics.txt`, and `reports/confusion_matrix.png`.

### Run a sample prediction

```bash
python predict.py
```

Example output using the built-in sample record (`age=30`, `Bachelors`, `Private`, `Prof-specialty`, `40 hrs/week`, `Never-married`):

- **Predicted income category:** `<=50K`
- **Class probabilities:** `<=50K: 86.46%`, `>50K: 13.54%`

*(Note: Edit `build_sample()` in `predict.py` to test different input records.)*

---

## Limitations & Future Improvements

- **Historical Bias & Fairness:** The 1994 US Census data reflects historical disparities across demographics such as `sex`, `race`, and `native_country`. Real-world systems must conduct fairness audits and carefully evaluate sensitive features.
- **Outdated Economic Baseline:** A `$50K` annual threshold from 1994 does not reflect modern income distributions or inflation.
- **Class Imbalance:** Only `24.09%` of rows belong to `>50K`, which contributes to lower recall (`0.6276`) on the minority class. Tuning the classification threshold or exploring `class_weight="balanced"` could improve recall at the cost of precision.
- **Feature Redundancy & Weights:** Both `education` and `education_num` represent education level, and `fnlwgt` is a census sampling weight that may not generalize well for individual predictions.
- **Single Model Baseline:** Only Logistic Regression is trained in this baseline task; future work can compare Random Forest, Gradient Boosting, or cross-validation with hyperparameter tuning.
- **Windows Note:** Because `requirements.txt` pins newer releases for Python 3.14, Windows Application Control / Smart App Control may occasionally scan or temporarily block unsigned `.pyd` extensions inside `.venv` on first import.
