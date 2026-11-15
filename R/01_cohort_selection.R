library(data.table)
library(dplyr)
library(janitor)
library(stringr)
library(readr)

options(scipen = 999)

source("R/config.R")
source("R/functions.R")


# ============================================================
# 1. FILE SETUP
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

length(faers_files)
length(demo_files)
length(drug_files)
length(indi_files)

# ============================================================
# 2. PEDIATRIC CANDIDATE SCREENING
# ============================================================

get_pediatric_caseids <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = demo_screen_cols,
    showProgress = FALSE
  )
  
  x[, age_years := convert_age_to_years(
    age,
    age_cod
  )]
  
  unique(
    x[
      !is.na(age_years) &
        age_years >= 0 &
        age_years < 18,
      caseid
    ]
  )
}

candidate_caseids <- unique(
  unlist(
    lapply(
      demo_files,
      get_pediatric_caseids
    )
  )
)

length(candidate_caseids)


# ============================================================
# 3. LATEST CASE VERSION
# ============================================================

get_candidate_demo <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = demo_candidate_cols,
    showProgress = FALSE
  )
  
  x[
    caseid %in% candidate_caseids
  ]
}

demo_candidates <- rbindlist(
  lapply(
    demo_files,
    get_candidate_demo
  ),
  use.names = TRUE
)

demo_candidates[
  , caseversion := as.numeric(caseversion)
]

demo_candidates[
  , fda_dt := as.numeric(fda_dt)
]

# Check follow-up versions
case_versions <- demo_candidates[
  , .(
    n_versions = uniqueN(caseversion)
  ),
  by = caseid
]

case_versions[
  , table(n_versions)
]

# Keep the latest version of each case
setorder(
  demo_candidates,
  caseid,
  -caseversion,
  -fda_dt
)

demo_latest <- demo_candidates[
  , .SD[1],
  by = caseid
]


# ============================================================
# 4. FINAL PEDIATRIC COHORT
# ============================================================

demo_latest[
  , age_years := convert_age_to_years(
    age,
    age_cod
  )
]

demo_ped <- demo_latest[
  !is.na(age_years) &
    age_years >= 0 &
    age_years < 18
]

ped_primaryids <- unique(
  demo_ped$primaryid
)

nrow(demo_ped)
length(ped_primaryids)


# ============================================================
# 5. PRIMARY SUSPECT DRUG REFERENCE
# ============================================================

get_pediatric_ps_drugs <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = drug_target_cols,
    showProgress = FALSE
  )
  
  x <- x[
    primaryid %in% ped_primaryids &
      role_cod == "PS"
  ]
  
  x[, drug_name := fifelse(
    !is.na(prod_ai) &
      trimws(prod_ai) != "",
    prod_ai,
    drugname
  )]
  
  x[, name_source := fifelse(
    !is.na(prod_ai) &
      trimws(prod_ai) != "",
    "prod_ai",
    "drugname"
  )]
  
  x[
    , .(
      drug_name,
      name_source
    )
  ]
}

pediatric_ps_drugs <- rbindlist(
  lapply(
    drug_files,
    get_pediatric_ps_drugs
  ),
  use.names = TRUE
)

drug_reference <- pediatric_ps_drugs[
  !is.na(drug_name) &
    trimws(drug_name) != "",
  .(
    n_records = .N
  ),
  by = .(
    drug_name,
    name_source
  )
]

setorder(
  drug_reference,
  -n_records,
  drug_name
)

# Export unique PS drugs for manual review
fwrite(
  drug_reference,
  file.path(
    review_files_dir,
    "pediatric_ps_drug_reference.csv"
  )
)

# Load manually classified drug reference
drug_reference_classified <- fread(
  file.path(
    manual_review_dir,
    "pediatric_ps_drug_reference_classified.csv"
  )
)

target_reference <- drug_reference_classified[
  include_target == 1,
  .(
    drug_name,
    name_source,
    canonical_name
  )
]


# ============================================================
# 6. TARGET PRIMARY SUSPECT DRUGS
# ============================================================

get_target_drug_data <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = drug_target_cols,
    showProgress = FALSE
  )
  
  x <- x[
    primaryid %in% ped_primaryids &
      role_cod == "PS"
  ]
  
  x[, drug_name := fifelse(
    !is.na(prod_ai) &
      trimws(prod_ai) != "",
    prod_ai,
    drugname
  )]
  
  x[, name_source := fifelse(
    !is.na(prod_ai) &
      trimws(prod_ai) != "",
    "prod_ai",
    "drugname"
  )]
  
  merge(
    x,
    target_reference,
    by = c(
      "drug_name",
      "name_source"
    ),
    all = FALSE
  )
}

drug_target_ped <- rbindlist(
  lapply(
    drug_files,
    get_target_drug_data
  ),
  use.names = TRUE
)

# Check repeated rows for the same drug
drug_target_ped[
  , .N,
  by = .(
    primaryid,
    drug_seq
  )
][
  N > 1
]

# One row per report and target PS drug
drug_target_unique <- unique(
  drug_target_ped[
    , .(
      primaryid,
      caseid,
      drug_seq,
      canonical_name
    )
  ]
)

target_primaryids <- unique(
  drug_target_unique$primaryid
)

# Check if a report contains more than one target PS drug
target_ps_count <- drug_target_unique[
  , .(
    n_target_ps = uniqueN(drug_seq)
  ),
  by = primaryid
]

target_ps_count[
  n_target_ps > 1
]


# ============================================================
# 7. INDICATION REFERENCE
# ============================================================

get_target_indications <- function(file) {
  
  x <- fread(
    file,
    sep = "$",
    select = indi_target_cols,
    showProgress = FALSE
  )
  
  x[
    primaryid %in% target_primaryids
  ]
}

indi_target <- rbindlist(
  lapply(
    indi_files,
    get_target_indications
  ),
  use.names = TRUE
)

# Link each indication to the corresponding target PS drug
target_ps_indi <- merge(
  drug_target_unique,
  indi_target,
  by.x = c(
    "primaryid",
    "caseid",
    "drug_seq"
  ),
  by.y = c(
    "primaryid",
    "caseid",
    "indi_drug_seq"
  ),
  all.x = TRUE
)

# Create indication reference for manual review
indication_reference <- target_ps_indi[
  !is.na(indi_pt) &
    trimws(indi_pt) != "",
  .(
    n_records = .N
  ),
  by = indi_pt
]

setorder(
  indication_reference,
  -n_records
)

# Export unique indications for manual review
fwrite(
  indication_reference,
  file.path(
    review_files_dir,
    "indication_reference_unclassified.csv"
  )
)

# Load manually classified indication reference
indication_reference_classified <- fread(
  file.path(
    manual_review_dir,
    "indication_reference_classified.csv"
  )
)


# ============================================================
# 8. FINAL ONCOLOGY COHORT
# ============================================================

included_indications <- indication_reference_classified[
  include_target == 1,
  .(
    indi_pt,
    indication_group
  )
]

target_ps_indi_classified <- merge(
  target_ps_indi,
  included_indications,
  by = "indi_pt",
  all = FALSE
)

oncology_primaryids <- unique(
  target_ps_indi_classified$primaryid
)

length(oncology_primaryids)


# ============================================================
# 9. MALIGNANCY GROUP
# ============================================================

# Check if any report belongs to more than one malignancy group
report_groups <- unique(
  target_ps_indi_classified[
    , .(
      primaryid,
      indication_group
    )
  ]
)

report_group_count <- report_groups[
  , .(
    n_groups = uniqueN(indication_group)
  ),
  by = primaryid
]

report_group_count[
  , .N,
  by = n_groups
]

report_malignancy_group <- copy(
  report_groups
)

setnames(
  report_malignancy_group,
  "indication_group",
  "malignancy_group"
)

report_malignancy_group[
  , .N,
  by = malignancy_group
][
  order(-N)
]


# ============================================================
# 10. SAVE FINAL COHORT
# ============================================================

saveRDS(
  oncology_primaryids,
  file.path(
    analysis_dir,
    "oncology_primaryids.rds"
  )
)

saveRDS(
  report_malignancy_group,
  file.path(
    analysis_dir,
    "report_malignancy_group.rds"
  )
)

saveRDS(
  drug_target_unique[
    primaryid %in% oncology_primaryids
  ],
  file.path(
    analysis_dir,
    "target_ps_drugs.rds"
  )
)


# ============================================================
# FINAL QC
# ============================================================

length(oncology_primaryids)

uniqueN(
  report_malignancy_group$primaryid
)

report_malignancy_group[
  , .N,
  by = malignancy_group
][
  order(-N)
]

