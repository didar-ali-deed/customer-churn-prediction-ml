# Customer Churn Prediction

A reproducible, Python-first machine learning project that predicts customer churn in a telecommunications dataset and helps prioritize customers for retention review.

The project covers data auditing, leakage-aware preprocessing, exploratory analysis, feature engineering, model comparison, hyperparameter tuning, threshold selection, held-out evaluation, and SHAP explainability. The workflow is implemented as executable Python scripts backed by reusable modules in `src/`—no Jupyter notebook runtime is required.

> **Important:** A churn prediction is a risk signal for review. It does not prove why a customer will leave, and it does not establish that a retention offer will prevent churn.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Project highlights

- End-to-end Python workflow split into nine ordered, independently executable stages.
- Reusable preprocessing and modeling code in `src/`; thin command-line runners in `scripts/`.
- Stratified train/test split with a fixed random seed (`42`).
- Training-only exploratory analysis, preprocessing, cross-validation, tuning, and threshold selection.
- Comparison of dummy, logistic regression, random forest, and XGBoost approaches.
- Cost-sensitive threshold selection using out-of-fold training predictions.
- Held-out evaluation with ROC-AUC, average precision, precision, recall, F1, Brier score, and confusion-matrix analysis.
- Global and local SHAP explanations, plus cautious business hypotheses.
- Saved reports, figures, tests, and reproducibility checks.

## Results

The figures below are from the committed evaluation artifacts. Cross-validation results and held-out test results are deliberately labeled separately.

### Held-out test performance

| Model / decision threshold | ROC-AUC | Average precision (PR-AUC) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Tuned XGBoost — 0.50 | 0.8440 | 0.6592 | 0.6725 | 0.5134 | 0.5823 |
| Tuned XGBoost — 0.16 | 0.8440 | 0.6592 | 0.4421 | 0.8925 | 0.5913 |

At threshold **0.16**, the model identifies more churners at the cost of more false-positive retention flags. The threshold was selected using training out-of-fold predictions, not by optimizing against test labels.

| Test decision rule | Missed churners | False-positive offers | Assumed cost units |
|---|---:|---:|---:|
| Threshold 0.50 | 181 | 93 | 998 |
| Training-selected threshold 0.16 | 40 | 419 | 619 |

The cost calculation assumes a missed churner costs five units and a false-positive offer costs one unit. These are illustrative business assumptions—not measured financial savings.

### Training cross-validation comparison

| Model | ROC-AUC | Average precision (AP) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Dummy (most frequent) | 0.5000 | 0.2644 | 0.0000 | 0.0000 | 0.0000 |
| Balanced logistic regression | 0.8465 | 0.6603 | 0.5182 | 0.8034 | 0.6300 |
| Random forest | 0.8461 | 0.6598 | 0.5395 | 0.7650 | 0.6327 |
| Initial XGBoost | 0.8478 | 0.6647 | 0.6666 | 0.5178 | 0.5827 |
| Tuned XGBoost | 0.8493 | 0.6646 | 0.6747 | 0.5165 | 0.5850 |

Tuned XGBoost achieved a mean training CV AP of **0.6646 ± 0.0429** (sample standard deviation across folds). Its gain from tuning was not meaningful; logistic regression remains a reasonable, simpler alternative. The same CV folds were used during model selection, so the selected CV score may be optimistic. The held-out test set provides the final reported assessment.

**Metric note:** AP means average precision, not trapezoidal area under the precision-recall curve.

### Evaluation visualizations

| ROC curve | Precision-recall curve |
|---|---|
| ![Test ROC curve](reports/figures/test_roc.png) | ![Test precision-recall curve](reports/figures/test_pr.png) |

| Confusion matrix | SHAP global importance |
|---|---|
| ![Test confusion matrix](reports/figures/test_confusion_matrix.png) | ![SHAP global importance](reports/figures/shap_bar.png) |

## Dataset

This project uses the **IBM Telco Customer Churn** dataset, available from [Kaggle — blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

1. Download the dataset from Kaggle.
2. Extract `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
3. Place it at `data/raw/telco.csv`.

The original dataset contains **7,043 customer records and 21 columns**, with an overall churn rate of approximately **26.54%**. The target is `Churn` (`Yes` / `No`). The raw CSV is intentionally not committed.

The cleaning workflow converts numeric fields, handles whitespace-only `TotalCharges` values for zero-tenure customers, normalizes service categories, removes the customer identifier, and removes duplicate rows. The cleaned dataset contains **7,021 rows**. The stratified 80/20 split contains **5,616 training rows** and **1,405 test rows**.

## Methodology

1. **Audit:** inspect schema, data types, missing values, duplicate records, unique identifiers, and target balance.
2. **Clean:** apply deterministic row-level cleaning rules and save a before/after comparison.
3. **Explore:** analyze churn rates and distributions using training data only.
4. **Engineer features:** derive business-oriented features and build fold-safe preprocessing.
5. **Establish baselines:** compare a dummy classifier and balanced logistic regression using stratified five-fold cross-validation.
6. **Train and tune:** compare logistic regression, random forest, and XGBoost; tune the selected candidate using training folds.
7. **Evaluate:** select a decision threshold from training out-of-fold predictions, then assess the locked model and threshold on the held-out test set.
8. **Explain:** generate global and local SHAP explanations for the frozen model.
9. **Summarize:** report metrics and demonstrate a single-customer prediction.

## Repository structure

```text
customer-churn-prediction-ml/
├── data/
│   ├── raw/                  # Place telco.csv here (not committed)
│   └── processed/            # Generated cleaned dataset
├── models/                   # Generated model artifacts
├── reports/
│   ├── figures/              # EDA, evaluation and SHAP plots
│   ├── *.csv                 # Metrics, predictions and feature reports
│   ├── *.json                # Evaluation and reproducibility metadata
│   └── *.md                  # Findings and business hypotheses
├── scripts/                  # Nine ordered Python entry points
├── src/                       # Reusable data, feature, training and evaluation modules
├── tests/                     # Automated tests
├── tools/                     # Reproduction and validation utilities
├── requirements.txt
└── README.md
```

## Installation

Validated originally on Windows with Python 3.11.9. Python 3.11 is recommended for reproducing the committed environment.

### Windows PowerShell

```powershell
git clone https://github.com/didar-ali-deed/customer-churn-prediction-ml.git
cd customer-churn-prediction-ml

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

If PowerShell blocks activation, use the virtual environment interpreter directly: `.\.venv\Scripts\python.exe`.

### macOS / Linux

```bash
git clone https://github.com/didar-ali-deed/customer-churn-prediction-ml.git
cd customer-churn-prediction-ml

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

The pinned requirements were originally generated and validated on Windows. Cross-platform installation may require platform-specific dependency adjustments.

## Run the project

After placing the real dataset at `data/raw/telco.csv`, run the scripts **in order** from the repository root:

```bash
python scripts/01_audit.py
python scripts/02_clean.py
python scripts/03_eda.py
python scripts/04_features.py
python scripts/05_baseline.py
python scripts/06_train.py
python scripts/07_evaluate.py
python scripts/08_explain.py
python scripts/09_summary.py
```

Or run the complete workflow, lint checks, and tests:

```bash
python -m tools.reproduce
```

Run quality checks separately:

```bash
python -m ruff check .
python -m pytest -q
```

Training and SHAP analysis may take several minutes. The workflow uses a fixed random seed of `42`. Generated datasets, models, figures, and reports are written to `data/processed/`, `models/`, and `reports/`.

## Business interpretation

The analysis highlights associations worth investigating—not proven causes of churn:

- **Contract type:** month-to-month customers show substantially higher observed churn than customers on longer contracts.
- **Internet service:** churn rates differ across internet service categories.
- **Payment method:** electronic-check customers show higher observed churn than automatic-payment groups.
- **Tenure:** newer customers show higher observed churn than long-tenure customers.
- **Monthly charges:** churners have a higher median monthly charge in this dataset.

Potential retention actions include improving early-customer onboarding, reviewing service experience, clarifying bills and plan value, and making payment options easier to understand. These ideas should be evaluated through controlled experiments before being treated as effective interventions.

## Limitations and responsible use

- The dataset is a historical sample; performance may change across providers, regions, and time periods.
- The held-out test set is a single evaluation sample and does not prove future production performance.
- Threshold costs are assumptions, not audited business costs or realized savings.
- SHAP describes model behavior and feature associations; it does not establish causality.
- Correlated features can share or redistribute explanation importance.
- A churn score should support human review, not automatically deny service or impose penalties.
- Only load model artifacts created by a trusted source.

## Author

**Didar Ali** — Computer Systems Engineering | Machine Learning & Data Analytics

- GitHub: [@didar-ali-deed](https://github.com/didar-ali-deed)
- Portfolio: [didar-ali.vercel.app](https://didar-ali.vercel.app)

---

If you find this project useful, consider giving the repository a ⭐.
