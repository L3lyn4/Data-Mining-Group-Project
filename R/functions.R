# ============================================================
# HELPER FUNCTIONS
# ============================================================

convert_age_to_years <- function(age, age_cod) {
  
  age <- as.numeric(age)
  
  fcase(
    age_cod == "YR",  age,
    age_cod == "MON", age / 12,
    age_cod == "WK",  age / 52.14,
    age_cod == "DY",  age / 365.25,
    age_cod == "HR",  age / (365.25 * 24),
    age_cod == "DEC", age * 10,
    default = NA_real_
  )
}


convert_weight_to_kg <- function(wt, wt_cod) {
  
  wt <- as.numeric(wt)
  
  fcase(
    wt_cod == "KG",  wt,
    wt_cod == "LBS", wt * 0.45359237,
    wt_cod == "GMS", wt / 1000,
    default = NA_real_
  )
}


date_precision <- function(x) {
  
  x <- trimws(as.character(x))
  
  fcase(
    is.na(x) | x == "", "missing",
    grepl("^\\d{8}$", x), "day",
    grepl("^\\d{6}$", x), "month",
    grepl("^\\d{4}$", x), "year",
    default = "invalid"
  )
}


get_single_value <- function(x) {
  
  x <- unique(
    as.character(
      x[
        !is.na(x) &
          trimws(as.character(x)) != ""
      ]
    )
  )
  
  if (length(x) == 1) {
    x
  } else {
    NA_character_
  }
}

has_conflict <- function(x) {
  
  x <- unique(
    as.character(
      x[
        !is.na(x) &
          trimws(as.character(x)) != ""
      ]
    )
  )
  
  as.integer(length(x) > 1)
}
