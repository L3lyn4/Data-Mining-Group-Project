# ============================================================
# PROJECT CONFIGURATION
# ============================================================

data_dir <- "original_faers_data"
manual_review_dir <- "manually_reviewed_files"
review_files_dir <- "files_for_manual_review"
analysis_dir <- "analysis_data"

years <- 2016:2025


# ============================================================
# COLUMNS USED FOR COHORT SELECTION
# ============================================================

demo_screen_cols <- c(
  "caseid",
  "age",
  "age_cod"
)

demo_candidate_cols <- c(
  "primaryid",
  "caseid",
  "caseversion",
  "fda_dt",
  "age",
  "age_cod"
)

drug_target_cols <- c(
  "primaryid",
  "caseid",
  "drug_seq",
  "role_cod",
  "prod_ai",
  "drugname"
)

indi_target_cols <- c(
  "primaryid",
  "caseid",
  "indi_drug_seq",
  "indi_pt"
)


# ============================================================
# COLUMNS USED FOR FEATURE EXTRACTION
# ============================================================

demo_feature_cols <- c(
  "primaryid",
  "event_dt",
  "age",
  "age_cod",
  "sex",
  "wt",
  "wt_cod",
  "occr_country"
)

drug_feature_cols <- c(
  "primaryid",
  "caseid",
  "drug_seq",
  "role_cod",
  "prod_ai",
  "drugname",
  "route",
  "dose_vbm",
  "cum_dose_chr",
  "cum_dose_unit",
  "dose_amt",
  "dose_unit",
  "dose_form",
  "dose_freq"
)

outc_cols <- c(
  "primaryid",
  "outc_cod"
)

reac_cols <- c(
  "primaryid",
  "pt"
)

ther_cols <- c(
  "primaryid",
  "caseid",
  "dsg_drug_seq",
  "start_dt",
  "dur",
  "dur_cod"
)

demo_feature_cols <- c(
  "primaryid",
  "fda_dt",
  "event_dt",
  "age",
  "age_cod",
  "sex",
  "wt",
  "wt_cod",
  "occr_country"
)
