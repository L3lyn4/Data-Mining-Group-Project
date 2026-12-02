library(data.table)
library(dplyr)
library(stringr)
library(readr)

options(scipen = 999)

source("R/config.R")
source("R/functions.R")


# ============================================================
# 1. LOAD FINAL COHORT
# ============================================================

oncology_primaryids <- readRDS(
  file.path(
    analysis_dir,
    "oncology_primaryids.rds"
  )
)

report_malignancy_group <- readRDS(
  file.path(
    analysis_dir,
    "report_malignancy_group.rds"
  )
)

target_ps_drugs <- readRDS(
  file.path(
    analysis_dir,
    "target_ps_drugs.rds"
  )
)

# ============================================================
# 2. FILE SETUP
# ============================================================

faers_files <- list.files(
  path = data_dir,
  pattern = "\\.txt$",
  recursive = TRUE,
  full.names = TRUE,
  ignore.case = TRUE
)

demo_files <- faers_files[
  str_detect(
    basename(faers_files),
    regex("^DEMO\\d{2}Q[1-4]\\.txt$", ignore_case = TRUE)
  )
]

drug_files <- faers_files[
  str_detect(
    basename(faers_files),
    regex("^DRUG\\d{2}Q[1-4]\\.txt$", ignore_case = TRUE)
  )
]

indi_files <- faers_files[
  str_detect(
    basename(faers_files),
    regex("^INDI\\d{2}Q[1-4]\\.txt$", ignore_case = TRUE)
  )
]

outc_files <- faers_files[
  str_detect(
    basename(faers_files),
    regex("^OUTC\\d{2}Q[1-4]\\.txt$", ignore_case = TRUE)
  )
]

reac_files <- faers_files[
  str_detect(
    basename(faers_files),
    regex("^REAC\\d{2}Q[1-4]\\.txt$", ignore_case = TRUE)
  )
]

ther_files <- faers_files[
  str_detect(
    basename(faers_files),
    regex("^THER\\d{2}Q[1-4]\\.txt$", ignore_case = TRUE)
  )
]

# ============================================================
# 3. TARGET: SERIOUS VS NON-SERIOUS
# ============================================================

get_oncology_outcomes <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = outc_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% oncology_primaryids
  ]
}

outc_oncology <- rbindlist(
  lapply(
    outc_files,
    get_oncology_outcomes
  ),
  use.names = TRUE
)

serious_codes <- c(
  "DE",
  "HO",
  "LT",
  "DS",
  "CA",
  "RI",
  "OT"
)

serious_by_report <- outc_oncology[
  ,
  .(
    serious = as.integer(
      any(
        outc_cod %in% serious_codes
      )
    )
  ),
  by = primaryid
]

analysis_cohort <- merge(
  report_malignancy_group,
  serious_by_report,
  by = "primaryid",
  all.x = TRUE
)

analysis_cohort[
  is.na(serious),
  serious := 0L
]

analysis_cohort[
  , .N,
  by = serious
]

# ============================================================
# 4. DEMO FEATURES
# ============================================================

get_oncology_demo <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = demo_feature_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% oncology_primaryids
  ]
}

demo_oncology <- rbindlist(
  lapply(
    demo_files,
    get_oncology_demo
  ),
  use.names = TRUE
)

# One row per report
demo_oncology <- unique(
  demo_oncology
)

# Simple transformations
demo_oncology[
  , age_years := convert_age_to_years(
    age,
    age_cod
  )
]

demo_oncology[
  , weight_kg := convert_weight_to_kg(
    wt,
    wt_cod
  )
]

demo_oncology[
  is.na(sex) | trimws(sex) == "",
  sex := "UNK"
]

# Date precision
demo_oncology[
  , event_dt_precision := date_precision(
    event_dt
  )
]

# Extract year when available
demo_oncology[
  , event_year := fifelse(
    event_dt_precision %in% c(
      "day",
      "month",
      "year"
    ),
    as.integer(substr(
      as.character(event_dt),
      1,
      4
    )),
    NA_integer_
  )
]

demo_features <- demo_oncology[
  ,
  .(
    primaryid,
    age_years,
    sex,
    weight_kg,
    occr_country,
    fda_dt,
    event_dt,
    event_dt_precision,
    event_year
  )
]

# FDA receipt date QC
sum(is.na(demo_features$fda_dt))

table(date_precision(demo_features$fda_dt))

summary(
  as.IDate(
    as.character(demo_features$fda_dt),
    format = "%Y%m%d"
  )
)

# QC
nrow(demo_features)
uniqueN(demo_features$primaryid)

demo_features[
  , .N,
  by = event_dt_precision
]

demo_features[
  , .N,
  by = sex
]

# ============================================================
# 5. DRUG FEATURES
# ============================================================

get_oncology_drugs <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = drug_feature_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% oncology_primaryids
  ]
}

drug_oncology <- rbindlist(
  lapply(
    drug_files,
    get_oncology_drugs
  ),
  use.names = TRUE
)

# QC
nrow(drug_oncology)
uniqueN(drug_oncology$primaryid)

# ============================================================
# 6. TARGET PS DRUG FEATURES
# ============================================================

drug_target_features <- merge(
  drug_oncology,
  target_ps_drugs,
  by = c(
    "primaryid",
    "caseid",
    "drug_seq"
  ),
  all = FALSE
)

# Check repeated rows for the same target drug
drug_target_features[
  , .N,
  by = .(
    primaryid,
    drug_seq
  )
][
  N > 1
]

# ============================================================
# 7. TARGET PS DRUG FEATURES
# ============================================================

drug_target_features <- merge(
  drug_oncology,
  target_ps_drugs,
  by = c(
    "primaryid",
    "caseid",
    "drug_seq"
  ),
  all = FALSE
)

# Check repeated rows for the same target drug
drug_target_features[
  , .N,
  by = .(
    primaryid,
    drug_seq
  )
][
  N > 1
]


# Aggregate target PS drug information to report level
target_drug_features <- drug_target_features[
  ,
  .(
    canonical_name = get_single_value(canonical_name),
    
    route = get_single_value(route),
    route_conflict = has_conflict(route),
    
    dose_vbm = get_single_value(dose_vbm),
    dose_vbm_conflict = has_conflict(dose_vbm),
    
    dose_amt = get_single_value(dose_amt),
    dose_amt_conflict = has_conflict(dose_amt),
    
    dose_unit = get_single_value(dose_unit),
    dose_unit_conflict = has_conflict(dose_unit),
    
    dose_form = get_single_value(dose_form),
    dose_form_conflict = has_conflict(dose_form),
    
    dose_freq = get_single_value(dose_freq),
    dose_freq_conflict = has_conflict(dose_freq),
    
    cum_dose_chr = get_single_value(cum_dose_chr),
    cum_dose_chr_conflict = has_conflict(cum_dose_chr),
    
    cum_dose_unit = get_single_value(cum_dose_unit),
    cum_dose_unit_conflict = has_conflict(cum_dose_unit)
  ),
  by = primaryid
]

# QC

nrow(target_drug_features)

uniqueN(
  target_drug_features$primaryid
)

# Number of conflicts by field
target_drug_features[
  ,
  .(
    route_conflicts = sum(route_conflict),
    dose_vbm_conflicts = sum(dose_vbm_conflict),
    dose_amt_conflicts = sum(dose_amt_conflict),
    dose_unit_conflicts = sum(dose_unit_conflict),
    dose_form_conflicts = sum(dose_form_conflict),
    dose_freq_conflicts = sum(dose_freq_conflict),
    cum_dose_chr_conflicts = sum(cum_dose_chr_conflict),
    cum_dose_unit_conflicts = sum(cum_dose_unit_conflict)
  )
]


# Reports with at least one conflicting target-drug field
conflict_ids <- target_drug_features[
  route_conflict == 1 |
    dose_vbm_conflict == 1 |
    dose_amt_conflict == 1 |
    dose_unit_conflict == 1 |
    dose_form_conflict == 1 |
    dose_freq_conflict == 1 |
    cum_dose_chr_conflict == 1 |
    cum_dose_unit_conflict == 1,
  primaryid
]

conflict_raw <- drug_target_features[
  primaryid %in% conflict_ids,
  .(
    primaryid,
    caseid,
    drug_seq,
    canonical_name,
    route,
    dose_vbm,
    dose_amt,
    dose_unit,
    dose_form,
    dose_freq,
    cum_dose_chr,
    cum_dose_unit
  )
][
  order(primaryid)
]

conflict_raw


# Overall conflict flag
target_drug_features[
  , target_drug_conflict := as.integer(
    route_conflict == 1 |
      dose_vbm_conflict == 1 |
      dose_amt_conflict == 1 |
      dose_unit_conflict == 1 |
      dose_form_conflict == 1 |
      dose_freq_conflict == 1 |
      cum_dose_chr_conflict == 1 |
      cum_dose_unit_conflict == 1
  )
]

target_drug_features[
  , .N,
  by = target_drug_conflict
]


# Missing values after aggregation
target_drug_features[
  ,
  lapply(
    .SD,
    function(x) {
      sum(
        is.na(x) |
          trimws(as.character(x)) == ""
      )
    }
  ),
  .SDcols = c(
    "canonical_name",
    "route",
    "dose_vbm",
    "dose_amt",
    "dose_unit",
    "dose_form",
    "dose_freq",
    "cum_dose_chr",
    "cum_dose_unit"
  )
]

# ============================================================
# 8. REACTION FEATURES
# ============================================================

get_oncology_reactions <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = reac_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% oncology_primaryids
  ]
}

reac_oncology <- rbindlist(
  lapply(
    reac_files,
    get_oncology_reactions
  ),
  use.names = TRUE
)

# Number of distinct reported MedDRA Preferred Terms per report
reaction_features <- reac_oncology[
  !is.na(pt) &
    trimws(pt) != "",
  .(
    reaction_count = uniqueN(pt)
  ),
  by = primaryid
]

# QC
nrow(reaction_features)

uniqueN(
  reaction_features$primaryid
)

summary(
  reaction_features$reaction_count
)

# ============================================================
# 9. INDICATION FEATURES
# ============================================================

get_oncology_indications <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = indi_target_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% oncology_primaryids
  ]
}

indi_oncology <- rbindlist(
  lapply(
    indi_files,
    get_oncology_indications
  ),
  use.names = TRUE
)

# Number of distinct reported indications per report
indication_features <- indi_oncology[
  !is.na(indi_pt) &
    trimws(indi_pt) != "",
  .(
    indication_count = uniqueN(indi_pt)
  ),
  by = primaryid
]

# QC
nrow(indication_features)

uniqueN(
  indication_features$primaryid
)

summary(
  indication_features$indication_count
)

# ============================================================
# 10. THERAPY FEATURES
# ============================================================

get_oncology_therapy <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = ther_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% oncology_primaryids
  ]
}

ther_oncology <- rbindlist(
  lapply(
    ther_files,
    get_oncology_therapy
  ),
  use.names = TRUE
)

# Keep THER rows corresponding to the target PS drug
target_ther <- merge(
  target_ps_drugs,
  ther_oncology,
  by.x = c(
    "primaryid",
    "caseid",
    "drug_seq"
  ),
  by.y = c(
    "primaryid",
    "caseid",
    "dsg_drug_seq"
  ),
  all.x = TRUE
)

# Check multiple THER rows for the same target drug
target_ther[
  , .N,
  by = .(
    primaryid,
    drug_seq
  )
][
  N > 1
]


# Date precision
target_ther[
  , start_dt_precision := date_precision(
    start_dt
  )
]

# Parse complete start dates only
target_ther[
  , start_date := as.IDate(
    fifelse(
      start_dt_precision == "day",
      as.character(start_dt),
      NA_character_
    ),
    format = "%Y%m%d"
  )
]

# Use earliest valid start date when multiple THER rows exist
therapy_features <- target_ther[
  ,
  .(
    start_date = {
      x <- start_date[!is.na(start_date)]
      if (length(x) == 0) as.IDate(NA) else min(x)
    },
    start_dt_precision = get_single_value(start_dt_precision)
  ),
  by = primaryid
]


# Add event date
therapy_features <- merge(
  therapy_features,
  demo_features[
    ,
    .(
      primaryid,
      event_dt,
      event_dt_precision
    )
  ],
  by = "primaryid",
  all.x = TRUE
)

# Parse complete event dates only
therapy_features[
  , event_date := as.IDate(
    fifelse(
      event_dt_precision == "day",
      as.character(event_dt),
      NA_character_
    ),
    format = "%Y%m%d"
  )
]

# Treatment start to event interval
therapy_features[
  , days_from_start_to_event := as.numeric(
    event_date - start_date
  )
]

# Negative intervals are treated as invalid
therapy_features[
  days_from_start_to_event < 0,
  days_from_start_to_event := NA_real_
]

# QC

nrow(therapy_features)

uniqueN(
  therapy_features$primaryid
)

summary(
  therapy_features$days_from_start_to_event
)

sum(
  is.na(
    therapy_features$days_from_start_to_event
  )
)

target_ther[
  , .N,
  by = start_dt_precision
]

# ============================================================
# 11. COMBINE REPORT-LEVEL FEATURES
# ============================================================

analysis_data_raw <- merge(
  analysis_cohort,
  demo_features,
  by = "primaryid",
  all.x = TRUE
)

analysis_data_raw <- merge(
  analysis_data_raw,
  target_drug_features,
  by = "primaryid",
  all.x = TRUE
)

analysis_data_raw <- merge(
  analysis_data_raw,
  reaction_features,
  by = "primaryid",
  all.x = TRUE
)

analysis_data_raw <- merge(
  analysis_data_raw,
  indication_features,
  by = "primaryid",
  all.x = TRUE
)

analysis_data_raw <- merge(
  analysis_data_raw,
  therapy_features[
    ,
    .(
      primaryid,
      start_date,
      start_dt_precision,
      event_date,
      days_from_start_to_event
    )
  ],
  by = "primaryid",
  all.x = TRUE
)


# ============================================================
# 12. FINAL QC
# ============================================================

nrow(analysis_data_raw)

uniqueN(
  analysis_data_raw$primaryid
)

analysis_data_raw[
  , .N,
  by = serious
]

analysis_data_raw[
  , .N,
  by = malignancy_group
]

sum(
  duplicated(
    analysis_data_raw$primaryid
  )
)


# ============================================================
# 13. SAVE RAW ANALYSIS DATASET
# ============================================================

saveRDS(
  analysis_data_raw,
  file.path(
    analysis_dir,
    "analysis_data_raw.rds"
  )
)

# Save unique drug records for feature engineering
drug_report_rows <- unique(
  drug_oncology[, .(primaryid, caseid, drug_seq)]
)

saveRDS(
  drug_report_rows,
  file.path(analysis_dir, "drug_report_rows.rds")
)

