# Lab 8 Task 6: Individual Project Milestone Audit & Deliverables

## 1. Executive Summary

As required by **Lab Manual 08** (Milestone 6) and the prompt guidelines:
- Labs 1–7 must remain strictly untouched.
- The existing Lab 4 individual project was audited to locate:
  1. Data pipeline
  2. Trained baseline model
  3. `metrics.json`
- In accordance with the prompt ("*Do not fabricate missing pipeline files, checkpoints, or metrics. If something is missing, report exactly what is missing*"), this audit transparently reports the exact status of the Lab 4 project.
- To fulfill the project milestone without mutating `lab04/`, the baseline model was trained and exported using the authentic untouched Lab 4 data pipeline into `lab08/milestone/`.

---

## 2. Audit Findings for Lab 4 Project

| Required Component | Expected Location | Status in `lab04/` | Details / Finding |
| :--- | :--- | :--- | :--- |
| **Data Pipeline** | `lab04/src/` & `run_pipeline.py` | **Present (Complete)** | Ingestion (`dataset.py`), validation (`validation.py`), stratified splitting & deduplication (`preprocessing.py`), feature engineering (`feature_engineering.py`), and pipeline runner (`run_pipeline.py`) are fully implemented and functional. |
| **Trained Baseline Model** | `lab04/results/` | **Missing in `lab04/results/`** | Lab 4 saved the fitted preprocessor to `lab04/results/preprocessor.joblib`, but the scikit-learn estimator (`LogisticRegression` baseline model) was evaluated in-memory inside `lab04/src/modeling.py` without serializing `baseline_model.joblib` to disk. |
| **`metrics.json`** | `lab04/results/` | **Missing in `lab04/results/`** | Lab 4 saved its evaluation metrics as `model_comparison.csv` and `model_comparison.md`, alongside a data validation report `validation_report.json`. A dedicated `metrics.json` file was not created in Lab 4. |

---

## 3. Milestone Preparation, Provenance & Verification

### Exact Training Pipeline & Configuration
To fulfill the milestone requirements while preserving the strict rule that Labs 1–7 must not be modified, the baseline estimator was regenerated in `lab08/milestone/` using the authentic, untouched Lab 4 codebase:
- **Raw Data Source**: `lab04/data/raw/adult_raw.parquet` (UCI Adult dataset, 48,842 instances).
- **Target Variable**: Binary `income` column mapped to 0 (`<=50K`) and 1 (`>50K`).
- **Feature Set**: Exactly 14 base features:
  - 6 Numerical: `age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`.
  - 8 Categorical: `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`.
- **Preprocessing Protocol**:
  - Exact 70/30 stratified train/test split with `random_state=42`.
  - Training-only deduplication (identifying and removing duplicates strictly within the training set).
  - Preprocessor fitted exclusively on the training set: `StandardScaler` for numerical features and `OneHotEncoder(handle_unknown='ignore')` for categorical features.
- **Model Configuration**: `LogisticRegression(max_iter=1000, random_state=42, solver='lbfgs')`.
- **Random Seed**: Exactly 42.

### Provenance & Academic Limitations
- **Not the Original Saved File**: We explicitly document that `lab08/milestone/baseline_model.joblib` is an **authentically regenerated model**, NOT an original file saved during the historical completion of Lab 4 (as Lab 4 evaluated the baseline model in memory and only serialized `preprocessor.joblib`).
- **Exact Metric Reproduction**: The regenerated model was evaluated on the untouched 30% test split, reproducing the exact evaluation metrics reported in `lab04/results/model_comparison.csv` down to four decimal places.
- **Exported Artifacts**:
  1. [`baseline_model.joblib`](baseline_model.joblib): Regenerated baseline estimator.
  2. [`preprocessor.joblib`](preprocessor.joblib): Fitted feature preprocessor.
  3. [`metrics.json`](metrics.json): Canonical metrics dictionary with full provenance metadata.

### Numerical Verification vs Lab 4

The resulting metrics are mathematically identical to `lab04/results/model_comparison.csv`:

| Metric | Authentic Lab 4 CSV | Generated `metrics.json` | Status |
| :--- | :--- | :--- | :--- |
| **Accuracy** | 0.8540 | 0.8540 | Exact Match |
| **F1-Score** | 0.6601 | 0.6601 | Exact Match |
| **Precision** | 0.7448 | 0.7448 | Exact Match |
| **Recall** | 0.5927 | 0.5927 | Exact Match |
| **ROC-AUC** | 0.9058 | 0.9058 | Exact Match |

---

## 4. Milestone Artifacts in Repository

All required milestone files are preserved in `lab08/milestone/`:
- `lab08/milestone/export_milestone.py`: Automated reproducible export pipeline.
- `lab08/milestone/baseline_model.joblib`: Serialized baseline estimator.
- `lab08/milestone/preprocessor.joblib`: Serialized preprocessor pipeline.
- `lab08/milestone/metrics.json`: Standardized JSON metric dictionary.
- `lab08/milestone/data_pipeline_manifest.json`: Cryptographic SHA256 integrity manifest.
