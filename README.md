# Serious Adverse Event Reporting in Pediatric Oncohematology (FAERS)

Classification of pediatric oncohematology FAERS reports (2016Q1–2025Q4) as serious or non-serious, testing whether engineered pharmacological features add predictive value.

## Running

Open `FAERS analysis.Rproj` and run the scripts in `R/` in order:

1. `01_cohort_selection.R` – pediatric oncology cohort
2. `02_feature_extraction.R` – target and report-level features
3. `03_data_cleaning.R` – cleaning and standardization
4. `04_baseline_feature_selection.R` – train/test split and Baseline selection
5. `05_feature_engineering.R` – five engineered features
6. `06_modeling_individual_EF.R`, `06_modeling_cumulative_EF.R` – cross-validation of engineered features
7. `07_test_set_evaluation.R` – final test-set evaluation of the three configurations
8. `08_model_interpretability.R` – SHAP analysis

Outputs are saved in `analysis_data/`. Raw FAERS quarterly files are not included; place them in `original_faers_data/` (needed only for scripts 01–02).

XGBoost results may differ slightly between platforms; reported results were produced on Windows.
