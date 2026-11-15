library(data.table)
library(dplyr)
library(stringr)

options(scipen = 999)

source("R/config.R")
source("R/functions.R")


# ============================================================
# 1. LOAD RAW ANALYSIS DATASET
# ============================================================

analysis_data_raw <- readRDS(
  file.path(
    analysis_dir,
    "analysis_data_raw.rds"
  )
)

nrow(analysis_data_raw)

uniqueN(
  analysis_data_raw$primaryid
)

sum(
  duplicated(
    analysis_data_raw$primaryid
  )
)

# ============================================================
# 2. MISSINGNESS
# ============================================================

missingness <- data.table(
  variable = names(analysis_data_raw),
  n_missing = sapply(
    analysis_data_raw,
    function(x) {
      sum(
        is.na(x) |
          trimws(as.character(x)) == ""
      )
    }
  )
)

missingness[
  , pct_missing := round(
    100 * n_missing / nrow(analysis_data_raw),
    1
  )
]

missingness[
  order(-pct_missing)
]

# ============================================================
# 3. NUMERIC RANGE CHECKS
# ============================================================

summary(
  analysis_data_raw$age_years
)

analysis_data_raw[
  age_years < 0 |
    age_years >= 18
]

summary(
  analysis_data_raw$weight_kg
)

analysis_data_raw[
  !is.na(weight_kg) &
    weight_kg <= 0
]

summary(
  analysis_data_raw$days_from_start_to_event
)

analysis_data_raw[
  !is.na(days_from_start_to_event) &
    days_from_start_to_event < 0
]

# ============================================================
# 4. CATEGORICAL FREQUENCIES
# ============================================================

analysis_data_raw[
  , .N,
  by = sex
][
  order(-N)
]

analysis_data_raw[
  , .N,
  by = malignancy_group
][
  order(-N)
]

analysis_data_raw[
  , .N,
  by = canonical_name
][
  order(-N)
]

analysis_data_raw[
  , .N,
  by = route
][
  order(-N)
]

analysis_data_raw[
  , .N,
  by = dose_form
][
  order(-N)
]

analysis_data_raw[
  , .N,
  by = dose_freq
][
  order(-N)
]

analysis_data_raw[
  , .N,
  by = occr_country
][
  order(-N)
]

# Rare levels
analysis_data_raw[
  , .N,
  by = canonical_name
][
  N < 10
][
  order(N)
]

analysis_data_raw[
  , .N,
  by = route
][
  N < 10
][
  order(N)
]

analysis_data_raw[
  , .N,
  by = occr_country
][
  N < 10
][
  order(N)
]

# ============================================================
# 5. STANDARDIZE CATEGORICAL VALUES
# ============================================================

analysis_data_clean <- copy(
  analysis_data_raw
)


# Route
analysis_data_clean[
  , route := trimws(route)
]

analysis_data_clean[
  route %in% c(
    "Oral",
    "Oral use"
  ),
  route := "Oral"
]

analysis_data_clean[
  route %in% c(
    "Intravenous (not otherwise specified)",
    "Intravenous drip",
    "Intravenous bolus"
  ),
  route := "Intravenous"
]

analysis_data_clean[
  route %in% c(
    "Unknown",
    ""
  ),
  route := NA_character_
]


# Dose form
analysis_data_clean[
  , dose_form := trimws(
    tolower(dose_form)
  )
]

analysis_data_clean[
  dose_form %in% c(
    "unknown",
    "unknown formulation",
    "formulation unknown"
  ),
  dose_form := NA_character_
]


# Group dose forms into broader categories
analysis_data_clean[
  , dose_form_group := fcase(
    
    dose_form %in% c(
      "tablet",
      "tablets",
      "film-coated tablet",
      "coated tablet",
      "dispersible tablet",
      "tablet for oral suspension",
      "orodispersible tablet"
    ),
    "tablet",
    
    dose_form %in% c(
      "capsule",
      "capsule, soft",
      "capsule, hard"
    ),
    "capsule",
    
    dose_form %in% c(
      "injection",
      "solution for injection",
      "powder for injection",
      "powder for solution for injection",
      "suspension for injection",
      "cell suspension for injection",
      "pump injection",
      "pump injection; injection"
    ),
    "injection",
    
    dose_form %in% c(
      "solution for infusion",
      "dispersion for infusion",
      "suspension for infusion",
      "powder for solution for infusion",
      "concentrate for solution for infusion",
      "infusion, solution",
      "infusion",
      "injection for infusion"
    ),
    "infusion",
    
    dose_form %in% c(
      "oral solution",
      "suspension"
    ),
    "oral_solution",
    
    dose_form %in% c(
      "investigational dosage form",
      "intravenous",
      "solution"
    ),
    "other_or_unspecified",
    
    default = NA_character_
  )
]


# Dose frequency
analysis_data_clean[
  , dose_freq := trimws(
    toupper(dose_freq)
  )
]

analysis_data_clean[
  dose_freq == "999",
  dose_freq := NA_character_
]


# Country
analysis_data_clean[
  , occr_country := trimws(
    occr_country
  )
]

analysis_data_clean[
  occr_country == "",
  occr_country := NA_character_
]

# QC

analysis_data_clean[
  , .N,
  by = route
][
  order(-N)
]

analysis_data_clean[
  , .N,
  by = dose_form
][
  order(-N)
]

analysis_data_clean[
  , .N,
  by = dose_form_group
][
  order(-N)
]

analysis_data_clean[
  , .N,
  by = dose_freq
][
  order(-N)
]

analysis_data_clean[
  , .N,
  by = occr_country
][
  order(-N)
]

# ============================================================
# 6. NUMERIC OUTLIERS
# ============================================================

summary(
  analysis_data_clean$weight_kg
)

quantile(
  analysis_data_clean$weight_kg,
  probs = c(
    0.01,
    0.05,
    0.25,
    0.50,
    0.75,
    0.95,
    0.99
  ),
  na.rm = TRUE
)

analysis_data_clean[
  !is.na(weight_kg)
][
  order(-weight_kg)
][
  1:20,
  .(
    primaryid,
    age_years,
    weight_kg,
    sex
  )
]


summary(
  analysis_data_clean$days_from_start_to_event
)

quantile(
  analysis_data_clean$days_from_start_to_event,
  probs = c(
    0.01,
    0.05,
    0.25,
    0.50,
    0.75,
    0.95,
    0.99
  ),
  na.rm = TRUE
)

analysis_data_clean[
  !is.na(days_from_start_to_event)
][
  order(-days_from_start_to_event)
][
  1:20,
  .(
    primaryid,
    canonical_name,
    start_date,
    event_date,
    days_from_start_to_event
  )
]

analysis_data_clean[
  !is.na(weight_kg) &
    (
      weight_kg > 100 |
        (age_years < 5 & weight_kg > 50)
    ),
  .(
    primaryid,
    age_years,
    weight_kg,
    sex
  )
][
  order(age_years, -weight_kg)
]

# Inspect original age and weight values for suspicious reports
suspicious_weight_ids <- analysis_data_clean[
  !is.na(weight_kg) &
    (
      (age_years < 5 & weight_kg > 50) |
        weight_kg > 150
    ),
  primaryid
]

demo_oncology[
  primaryid %in% suspicious_weight_ids,
  .(
    primaryid,
    age,
    age_cod,
    age_years = convert_age_to_years(age, age_cod),
    wt,
    wt_cod,
    weight_kg = convert_weight_to_kg(wt, wt_cod),
    sex
  )
][
  order(age_years, -weight_kg)
]

# Flag clearly implausible age-weight combinations
analysis_data_clean[
  , weight_invalid_flag := as.integer(
    !is.na(weight_kg) &
      age_years < 3 &
      weight_kg > 50
  )
]

analysis_data_clean[
  , .N,
  by = weight_invalid_flag
]

# Inspect flagged reports
analysis_data_clean[
  weight_invalid_flag == 1,
  .(
    primaryid,
    age_years,
    weight_kg,
    sex
  )
][
  order(age_years)
]

analysis_data_clean[
  weight_invalid_flag == 1,
  weight_kg := NA_real_
]

# ============================================================
# 7. SAVE CLEAN ANALYSIS DATASET
# ============================================================

saveRDS(
  analysis_data_clean,
  file.path(
    analysis_dir,
    "analysis_data_clean.rds"
  )
)

nrow(analysis_data_clean)
uniqueN(analysis_data_clean$primaryid)
