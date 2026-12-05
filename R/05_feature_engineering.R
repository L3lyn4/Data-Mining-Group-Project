library(data.table)

source("R/config.R")
source("R/functions.R")

# ------------------------------------------------------------
# Load cleaned analysis data
# ------------------------------------------------------------

dt <- as.data.table(
  readRDS(file.path(analysis_dir, "analysis_data_clean.rds"))
)

target_ps <- as.data.table(
  readRDS(file.path(analysis_dir, "target_ps_drugs.rds"))
)

all_drugs <- as.data.table(
  readRDS(file.path(analysis_dir, "drug_report_rows.rds"))
)

# ------------------------------------------------------------
# Create manual-review template for engineered drug features
# ------------------------------------------------------------

drug_ref_path <- file.path(
  review_files_dir,
  "target_drug_feature_reference.csv"
)

if (!file.exists(drug_ref_path)) {
  
  drug_ref <- unique(
    target_ps[, .(canonical_name)]
  )
  
  setorder(drug_ref, canonical_name)
  
  drug_ref[
    ,
    `:=`(
      therapy_type = NA_character_,
      regulatory_event_type = NA_character_,
      event_date = NA_character_,
      minimum_approved_age_years = NA_real_,
      indication_scope = NA_character_,
      source = NA_character_,
      notes = NA_character_
    )
  ]
  
  fwrite(
    drug_ref,
    drug_ref_path,
    na = ""
  )
}

# ------------------------------------------------------------
# Load manually reviewed drug reference
# ------------------------------------------------------------

drug_ref <- fread(
  file.path(manual_review_dir, "target_drug_feature_reference.csv"),
  na.strings = c("", "NA")
)

drug_ref[, event_date := as.IDate(event_date, format = "%Y-%m-%d")]

# Reference data QC

nrow(drug_ref)
uniqueN(drug_ref$canonical_name)

table(drug_ref$regulatory_event_type)
table(drug_ref$therapy_type)

setdiff(target_ps$canonical_name, drug_ref$canonical_name)
setdiff(drug_ref$canonical_name, target_ps$canonical_name)

sum(is.na(drug_ref$event_date))

drug_ref[
  regulatory_event_type == "initial_marketing_authorization",
  .N,
  by = canonical_name
][N != 1]

drug_ref[
  ,
  .(n_types = uniqueN(therapy_type)),
  by = canonical_name
][n_types != 1]

"fda_dt" %in% names(dt)
sum(is.na(dt$fda_dt))
nrow(dt)
uniqueN(dt$primaryid)

# ------------------------------------------------------------
# Therapy type
# ------------------------------------------------------------

therapy_ref <- unique(
  drug_ref[, .(canonical_name, therapy_type)]
)

dt <- merge(
  dt,
  therapy_ref,
  by = "canonical_name",
  all.x = TRUE
)

# QC
table(dt$therapy_type, useNA = "ifany")
sum(is.na(dt$therapy_type))
nrow(dt)
uniqueN(dt$primaryid)

# ------------------------------------------------------------
# Malignancy group QC
# ------------------------------------------------------------

table(dt$malignancy_group, useNA = "ifany")

# ------------------------------------------------------------
# Report date
# ------------------------------------------------------------

dt[, report_date := as.IDate(
  as.character(fda_dt),
  format = "%Y%m%d"
)]

# QC
sum(is.na(dt$report_date))
summary(dt$report_date)

# ------------------------------------------------------------
# Years since initial marketing authorization
# ------------------------------------------------------------

initial_auth_ref <- drug_ref[
  regulatory_event_type == "initial_marketing_authorization",
  .(
    canonical_name,
    initial_auth_date = event_date
  )
]

dt <- merge(
  dt,
  initial_auth_ref,
  by = "canonical_name",
  all.x = TRUE
)

dt[
  , years_since_init_marketing_auth :=
    as.numeric(report_date - initial_auth_date) / 365.25
]

#QC 

sum(is.na(dt$initial_auth_date))

summary(dt$years_since_init_marketing_auth)

sum(
  dt$years_since_init_marketing_auth < 0,
  na.rm = TRUE
)

dt[
  years_since_init_marketing_auth < 0,
  .(
    primaryid,
    canonical_name,
    report_date,
    initial_auth_date,
    years_since_init_marketing_auth
  )
]

nrow(dt)
uniqueN(dt$primaryid)

# ------------------------------------------------------------
# Pediatric approval status
# ------------------------------------------------------------

pediatric_auth_ref <- drug_ref[
  regulatory_event_type == "pediatric_approval",
  .(
    first_pediatric_approval_date = min(event_date)
  ),
  by = canonical_name
]

dt <- merge(
  dt,
  pediatric_auth_ref,
  by = "canonical_name",
  all.x = TRUE
)

dt[
  , pediatric_approval_status := as.integer(
    !is.na(first_pediatric_approval_date) &
      report_date >= first_pediatric_approval_date
  )
]

#QC

nrow(pediatric_auth_ref)

table(dt$pediatric_approval_status, useNA = "ifany")

dt[
  ,
  .N,
  by = .(canonical_name, pediatric_approval_status)
][order(canonical_name, pediatric_approval_status)]

nrow(dt)
uniqueN(dt$primaryid)

# ------------------------------------------------------------
# Years since pediatric approval
# ------------------------------------------------------------

dt[
  ,
  years_since_pediatric_approval := fifelse(
    pediatric_approval_status == 1L,
    as.numeric(report_date - first_pediatric_approval_date) / 365.25,
    NA_real_
  )
]

#QC

summary(dt$years_since_pediatric_approval)

sum(is.na(dt$years_since_pediatric_approval))

sum(
  dt$years_since_pediatric_approval < 0,
  na.rm = TRUE
)

table(
  dt$pediatric_approval_status,
  is.na(dt$years_since_pediatric_approval)
)

# ------------------------------------------------------------
# Age from approved age
# ------------------------------------------------------------

pediatric_age_ref <- drug_ref[
  regulatory_event_type == "pediatric_approval" &
    !is.na(minimum_approved_age_years),
  .(
    canonical_name,
    event_date,
    minimum_approved_age_years
  )
]

report_age_ref <- merge(
  dt[, .(primaryid, canonical_name, report_date)],
  pediatric_age_ref,
  by = "canonical_name",
  allow.cartesian = TRUE
)

minimum_age_by_report <- report_age_ref[
  event_date <= report_date,
  .(
    minimum_approved_age_years = min(minimum_approved_age_years)
  ),
  by = primaryid
]

dt <- merge(
  dt,
  minimum_age_by_report,
  by = "primaryid",
  all.x = TRUE
)

dt[
  ,
  age_from_approved_age :=
    age_years - minimum_approved_age_years
]

#QC

summary(dt$minimum_approved_age_years)

summary(dt$age_from_approved_age)

table(
  dt$pediatric_approval_status,
  is.na(dt$age_from_approved_age)
)

dt[
  ,
  .N,
  by = .(canonical_name, minimum_approved_age_years)
][order(canonical_name, minimum_approved_age_years)]

nrow(dt)
uniqueN(dt$primaryid)

# ------------------------------------------------------------
# Final QC
# ------------------------------------------------------------

engineered_features <- c(
  "therapy_type",
  "malignancy_group",
  "pediatric_approval_status",
  "age_from_approved_age",
  "years_since_init_marketing_auth",
  "years_since_pediatric_approval"
)

dt[
  ,
  lapply(.SD, function(x) sum(is.na(x))),
  .SDcols = engineered_features
]

nrow(dt)
uniqueN(dt$primaryid)

table(dt$serious)

# ------------------------------------------------------------
# Save engineered analysis dataset
# ------------------------------------------------------------

saveRDS(
  dt,
  file.path(analysis_dir, "analysis_data_engineered.rds")
)
