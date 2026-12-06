# Interpretable ML to Predict Serious Adverse Event Reporting in Pediatric Oncohematology Using FAERS

Classification of pediatric oncohematology FAERS reports (2016Q1–2025Q4) as serious or non-serious, and assessment of whether engineered pharmacological and regulatory features add predictive value beyond standard FAERS variables.

## Running the pipeline

Open `FAERS analysis.Rproj` (so the working directory is the project root) and run the scripts in order:

| Script | Purpose | Main outputs |
|---|---|---|
| `R/01_cohort_selection.R` | Pediatric reports, latest case version, target Primary Suspect drugs, oncology indications | `analysis_data/` (cohort IDs, target drugs) |
| `R/02_feature_extraction.R` | Serious/non-serious target and report-level features | `analysis_data/analysis_data_raw.rds` |
| `R/03_data_cleaning.R` | Standardization of categorical values, range and outlier checks | `analysis_data/analysis_data_clean.rds` |
| `R/04_baseline_feature_selection.R` | Stratified 80/20 split, CV folds, comparison of 12 candidate feature sets, selection of the Baseline (RF top 10) | `analysis_data/data_partition.rds`, `analysis_data/baseline_*` |
| `R/05_feature_engineering.R` | Five engineered features from the drug-level regulatory reference | `analysis_data/analysis_data_engineered.rds` |
| `R/06_modeling_individual_EF.R` | CV: each engineered feature added individually to the Baseline | `analysis_data/classification_individual_EF/` |
| `R/06_modeling_cumulative_EF.R` | CV: engineered features added cumulatively | `analysis_data/classification_cumulative_EF/` |
| `R/07_test_set_evaluation.R` | Held-out test set: Baseline, Baseline + 1 EF, Baseline + all EF for Ridge, Random Forest and XGBoost; bootstrap CIs and DeLong tests | `analysis_data/test_set_evaluation/` (metrics, predictions, fitted models) |
| `R/08_model_interpretability.R` | SHAP for the Baseline + all EF XGBoost model, tree-based feature importance | `analysis_data/model_interpretability/` |

`R/config.R` (paths, years, column selections) and `R/functions.R` (shared helpers) are sourced by the scripts.

## Data

- **Raw FAERS data** is not included. Download the quarterly ASCII files (2016Q1–2025Q4) from the [FDA FAERS quarterly data files](https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html) and place them in `original_faers_data/` (subfolders are fine; files are found by name, e.g. `DEMO16Q1.txt`). Only scripts 01–02 read the raw data; all later steps run from the files in `analysis_data/`.
- **Manual review**: `01_cohort_selection.R` and `05_feature_engineering.R` export reference tables to `files_for_manual_review/`; their manually classified versions are read from `manually_reviewed_files/`, including the drug-level regulatory reference (`target_drug_feature_reference.csv`) used in `05_feature_engineering.R`.

## Software

R 4.6 with packages `data.table`, `dplyr`, `janitor`, `stringr`, `readr`, `caret`, `recipes`, `glmnet`, `randomForest`, `xgboost` (3.2.1.1), `pROC`, `ggplot2` and `bit64`. Exact versions for each analysis step are recorded in the `r_session_info.txt` files in the output folders.

Random seeds are fixed (`set.seed(2026)`). Ridge and Random Forest results are fully reproducible; XGBoost results can differ slightly between platforms (e.g. Windows x86 vs macOS ARM) even with the same package version. The reported results were produced on Windows.
