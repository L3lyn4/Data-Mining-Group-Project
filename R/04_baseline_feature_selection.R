# ============================================================
# BASELINE FEATURE SELECTION
# ============================================================

# Objective:
# Identify and justify a suitable set of FAERS-derived
# baseline predictors for report seriousness classification.

# ============================================================
# 1. PACKAGES AND REPRODUCIBILITY
# ============================================================

required <- c(
  "data.table",
  "bit64",
  "caret",
  "car",
  "recipes",
  "glmnet",
  "pROC",
  "randomForest",
  "xgboost",
  "ggplot2",
  "ggrepel",
  "plotROC"
)

missing_pkgs <- required[
  !vapply(required, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_pkgs)) {
  stop("Install missing packages: ", paste(missing_pkgs, collapse = ", "))
}

set.seed(2026)

# ============================================================
# 2. LOAD CLEAN ANALYSIS DATASET
# ============================================================

input_file <- file.path("analysis_data", "analysis_data_clean.rds")

loadNamespace("bit64")
raw <- as.data.frame(readRDS(input_file))

raw$primaryid <- as.character(raw$primaryid)

stopifnot(
  !anyNA(raw$primaryid),
  all(nzchar(raw$primaryid)),
  !anyDuplicated(raw$primaryid),
  !anyNA(raw$serious),
  all(as.character(raw$serious) %in% c("0", "1"))
)

dim(raw)
names(raw)
table(raw$serious)

# The cleaned dataset contains 4,115 unique reports and 37 variables.

# ============================================================
# 3. REPORT DATE AND YEAR DERIVATION
# ============================================================

# FDA receipt dates are complete, unlike adverse event dates.
# Report date and year are derived from fda_dt.

raw$report_date <- as.Date(
  as.character(raw$fda_dt),
  format = "%Y%m%d"
)

raw$report_year <- as.integer(format(raw$report_date, "%Y"))

stopifnot(!anyNA(raw$report_date))

dim(raw)
summary(raw$report_date)
table(raw$report_year)

# Report dates cover 2016–2025 with no missing values.

# ============================================================
# 4. OUTCOME ENCODING AND TRAIN/TEST PARTITION
# ============================================================

raw$serious <- factor(
  ifelse(raw$serious == 1, "Serious", "NonSerious"),
  levels = c("Serious", "NonSerious")
)

# Stratified 80/20 holdout preserves the original class imbalance.
# Data-driven feature selection is restricted to the training set.

set.seed(2026)

idx <- caret::createDataPartition(
  raw$serious, p = 0.8, list = FALSE
)

train_raw <- raw[idx, , drop = FALSE]
test_raw <- raw[-idx, , drop = FALSE]

stopifnot(
  length(intersect(train_raw$primaryid, test_raw$primaryid)) == 0,
  nrow(train_raw) + nrow(test_raw) == nrow(raw)
)

dim(train_raw)
dim(test_raw)

table(train_raw$serious)
table(test_raw$serious)

prop.table(table(train_raw$serious))
prop.table(table(test_raw$serious))

# Report identifiers are retained to ensure consistent
# partitions across subsequent modeling experiments.

data_partition <- data.frame(
  primaryid = c(train_raw$primaryid, test_raw$primaryid),
  partition = c(
    rep("train", nrow(train_raw)),
    rep("test", nrow(test_raw))
  )
)

saveRDS(
  data_partition,
  file.path("analysis_data", "data_partition.rds")
)

# The split produced 3,293 training and 822 test reports,
# with approximately 91.2% serious reports in both subsets.

# ============================================================
# 5. INITIAL FEATURE SCREENING
# ============================================================

feature_overview <- data.frame(
  feature = names(train_raw),
  type = sapply(train_raw, function(x) class(x)[1]),
  n_unique = sapply(train_raw, function(x) {
    length(unique(x[!is.na(x) & trimws(as.character(x)) != ""]))
  }),
  n_missing = sapply(train_raw, function(x) {
    sum(is.na(x) | trimws(as.character(x)) == "")
  })
)

feature_overview$missing_pct <- round(
  100 * feature_overview$n_missing / nrow(train_raw), 2
)

rownames(feature_overview) <- NULL

print(feature_overview, row.names = FALSE)

# Report identifiers, the outcome and raw dates are excluded
# from the candidate predictor set. Derived temporal features
# are retained instead.

# Grouped dose form is preferred over the original formulation.
# Unstandardized dose measurements are not directly comparable
# across drugs and dosing units.

excluded_features <- c(
  "primaryid", "serious",
  "fda_dt", "report_date",
  "event_dt", "event_date", "start_date",
  "dose_form", "dose_vbm",
  "dose_amt", "dose_unit",
  "cum_dose_chr", "cum_dose_unit"
)

# Five conflict indicators have zero variance in the training set.

zero_variance_features <- feature_overview$feature[
  feature_overview$n_unique <= 1
]

candidate_features <- setdiff(
  names(train_raw),
  c(excluded_features, zero_variance_features)
)

length(candidate_features)
candidate_features

candidate_overview <- feature_overview[
  feature_overview$feature %in% candidate_features,
]

print(candidate_overview, row.names = FALSE)

# ============================================================
# 6. MISSINGNESS ANALYSIS
# ============================================================

missingness_results <- do.call(
  rbind,
  lapply(candidate_features, function(v) {
    
    x <- train_raw[[v]]
    missing <- is.na(x) | trimws(as.character(x)) == ""
    
    serious_pct <- 100 * mean(
      missing[train_raw$serious == "Serious"]
    )
    
    nonserious_pct <- 100 * mean(
      missing[train_raw$serious == "NonSerious"]
    )
    
    p_value <- if (any(missing) && any(!missing)) {
      fisher.test(table(missing, train_raw$serious))$p.value
    } else {
      NA_real_
    }
    
    data.frame(
      feature = v,
      missing_pct = 100 * mean(missing),
      serious_missing_pct = serious_pct,
      nonserious_missing_pct = nonserious_pct,
      difference_pp = serious_pct - nonserious_pct,
      p_value = p_value
    )
  })
)

# BH adjustment accounts for multiple missingness tests.

missingness_results$p_adjusted <- p.adjust(
  missingness_results$p_value,
  method = "BH"
)

missingness_results <- missingness_results[
  missingness_results$missing_pct > 0,
]

missingness_results <- missingness_results[
  order(-missingness_results$missing_pct),
]

print(missingness_results, row.names = FALSE, digits = 4)

# Missingness is significantly associated with seriousness
# for five predictors after BH adjustment.
# High missingness alone is not used as an exclusion criterion.

# ============================================================
# 7. NEAR-ZERO VARIANCE
# ============================================================

nzv_results <- caret::nearZeroVar(
  train_raw[, candidate_features, drop = FALSE],
  freqCut = 95 / 5,
  uniqueCut = 10,
  saveMetrics = TRUE
)

nzv_results$feature <- rownames(nzv_results)
rownames(nzv_results) <- NULL

nzv_results <- nzv_results[
  , c("feature", "freqRatio", "percentUnique", "zeroVar", "nzv")
]

print(nzv_results, row.names = FALSE)

nzv_features <- nzv_results$feature[nzv_results$nzv]

nzv_features

# Five quality-control flags exhibit near-zero variance,
# with only 1–12 flagged reports per variable.
# These flags are excluded due to their limited variability
# and quality-control purpose.

candidate_features <- setdiff(candidate_features, nzv_features)

length(candidate_features)
candidate_features

# ============================================================
# 8. CORRELATION ANALYSIS
# ============================================================

numeric_features <- candidate_features[
  vapply(train_raw[candidate_features], is.numeric, logical(1))
]

numeric_data <- train_raw[, numeric_features, drop = FALSE]

spearman_cor <- cor(
  numeric_data,
  method = "spearman",
  use = "pairwise.complete.obs"
)

pairwise_n <- crossprod(
  1L * !is.na(as.matrix(numeric_data))
)

print(round(spearman_cor, 3))
print(pairwise_n)

high_cor_idx <- which(
  abs(spearman_cor) >= 0.7 & upper.tri(spearman_cor),
  arr.ind = TRUE
)

high_cor_pairs <- data.frame(
  feature_1 = rownames(spearman_cor)[high_cor_idx[, 1]],
  feature_2 = colnames(spearman_cor)[high_cor_idx[, 2]],
  correlation = spearman_cor[high_cor_idx],
  n_observations = pairwise_n[high_cor_idx]
)

print(high_cor_pairs, row.names = FALSE)

# Strong correlations were identified between age and weight
# (rho = 0.850) and between event and report year (rho = 0.860).
# Weight and event year remain candidates for further evaluation
# due to their informative missingness.

# ------------------------------------------------------------
# Categorical associations
# ------------------------------------------------------------

categorical_features <- setdiff(
  candidate_features, numeric_features
)

cramers_v <- function(x, y) {
  
  complete <- complete.cases(x, y) &
    trimws(as.character(x)) != "" &
    trimws(as.character(y)) != ""
  
  tab <- table(
    droplevels(as.factor(x[complete])),
    droplevels(as.factor(y[complete]))
  )
  
  n <- sum(tab)
  r <- nrow(tab)
  k <- ncol(tab)
  
  if (n <= 1 || r < 2 || k < 2) return(NA_real_)
  
  chi2 <- suppressWarnings(
    chisq.test(tab, correct = FALSE)$statistic
  )
  
  phi2 <- as.numeric(chi2) / n
  
  phi2_corrected <- max(
    0, phi2 - (k - 1) * (r - 1) / (n - 1)
  )
  
  r_corrected <- r - (r - 1)^2 / (n - 1)
  k_corrected <- k - (k - 1)^2 / (n - 1)
  
  denominator <- min(r_corrected - 1, k_corrected - 1)
  
  if (denominator <= 0) return(NA_real_)
  
  sqrt(phi2_corrected / denominator)
}

cramers_matrix <- matrix(
  NA_real_,
  nrow = length(categorical_features),
  ncol = length(categorical_features),
  dimnames = list(categorical_features, categorical_features)
)

for (i in seq_along(categorical_features)) {
  for (j in seq_along(categorical_features)) {
    
    cramers_matrix[i, j] <- cramers_v(
      train_raw[[categorical_features[i]]],
      train_raw[[categorical_features[j]]]
    )
  }
}

print(round(cramers_matrix, 3))

high_assoc_idx <- which(
  cramers_matrix >= 0.7 & upper.tri(cramers_matrix),
  arr.ind = TRUE
)

high_assoc_pairs <- data.frame(
  feature_1 = rownames(cramers_matrix)[high_assoc_idx[, 1]],
  feature_2 = colnames(cramers_matrix)[high_assoc_idx[, 2]],
  cramers_v = cramers_matrix[high_assoc_idx]
)

print(high_assoc_pairs, row.names = FALSE)

# A strong association was identified between canonical_name
# and dose_form_group (Cramer's V = 0.792), reflecting
# drug-specific formulations.
# Both predictors are retained for further evaluation.

# ------------------------------------------------------------
# Numerical-categorical associations
# ------------------------------------------------------------

correlation_ratio <- function(x, group) {
  
  complete <- complete.cases(x, group) &
    trimws(as.character(group)) != ""
  
  x <- x[complete]
  group <- droplevels(as.factor(group[complete]))
  
  if (length(x) < 2 || nlevels(group) < 2) {
    return(NA_real_)
  }
  
  ss_total <- sum((x - mean(x))^2)
  
  if (ss_total == 0) return(NA_real_)
  
  group_means <- tapply(x, group, mean)
  group_sizes <- table(group)
  
  ss_between <- sum(
    group_sizes * (group_means - mean(x))^2
  )
  
  sqrt(ss_between / ss_total)
}

eta_matrix <- matrix(
  NA_real_,
  nrow = length(numeric_features),
  ncol = length(categorical_features),
  dimnames = list(numeric_features, categorical_features)
)

for (i in seq_along(numeric_features)) {
  for (j in seq_along(categorical_features)) {
    
    eta_matrix[i, j] <- correlation_ratio(
      train_raw[[numeric_features[i]]],
      train_raw[[categorical_features[j]]]
    )
  }
}

print(round(eta_matrix, 3))

high_eta_idx <- which(
  eta_matrix >= 0.7,
  arr.ind = TRUE
)

high_eta_pairs <- data.frame(
  numeric_feature = rownames(eta_matrix)[high_eta_idx[, 1]],
  categorical_feature = colnames(eta_matrix)[high_eta_idx[, 2]],
  eta = eta_matrix[high_eta_idx]
)

print(high_eta_pairs, row.names = FALSE)

table(train_raw$event_dt_precision[
  !is.na(train_raw$days_from_start_to_event)
])

table(train_raw$start_dt_precision[
  !is.na(train_raw$days_from_start_to_event)
])

# Time to event is available only when both dates have day-level
# precision, explaining the undefined correlation ratios.

# ============================================================
# 9. MULTICOLLINEARITY ANALYSIS
# ============================================================

vif_data <- train_raw[, c("serious", candidate_features)]

# Median imputation for numerical predictors.

for (v in numeric_features) {
  vif_data[[v]][is.na(vif_data[[v]])] <-
    median(vif_data[[v]], na.rm = TRUE)
}

# Explicit missing categories and pooling of rare levels.

for (v in categorical_features) {
  
  x <- as.character(vif_data[[v]])
  x[is.na(x) | trimws(x) == ""] <- "Missing"
  
  proportions <- prop.table(table(x))
  rare_levels <- names(proportions[proportions < 0.01])
  rare_levels <- setdiff(rare_levels, "Missing")
  
  x[x %in% rare_levels] <- "Other"
  
  vif_data[[v]] <- factor(x)
}

vif_model <- lm(
  I(as.integer(serious == "Serious")) ~ .,
  data = vif_data
)

alias(vif_model)$Complete

# No exact multicollinearity was detected.

gvif_results <- as.data.frame(car::vif(vif_model))

gvif_results$feature <- rownames(gvif_results)
rownames(gvif_results) <- NULL

names(gvif_results)[1:3] <- c("GVIF", "Df", "GVIF_adjusted")

gvif_results <- gvif_results[
  order(-gvif_results$GVIF_adjusted),
  c("feature", "GVIF", "Df", "GVIF_adjusted")
]

print(gvif_results, row.names = FALSE)

# An adjusted GVIF threshold of 2 is used as a heuristic,
# corresponding to VIF = 4 for single-degree-of-freedom terms.
# All adjusted GVIF values range from 1.026 to 1.404.
# No predictors are excluded based on multicollinearity.

# ============================================================
# 10. LOGISTIC REGRESSION - PREDICTOR SIGNIFICANCE
# ============================================================

logistic_model <- glm(
  I(as.integer(serious == "Serious")) ~ .,
  data = vif_data,
  family = binomial()
)

logistic_model$converged

range(fitted(logistic_model))

lrt_results <- drop1(logistic_model, test = "Chisq")

print(lrt_results)

for (v in categorical_features) {
  tab <- table(vif_data[[v]], vif_data$serious)
  
  separated <- tab[
    rowSums(tab == 0) > 0,
    , drop = FALSE
  ]
  
  if (nrow(separated) > 0) {
    cat("\n", v, "\n")
    print(separated)
  }
}

# Several country, drug and dose-form levels contain only
# serious reports, indicating quasi-complete separation.
# Unpenalized logistic regression inference may be unreliable.
# No predictors are excluded based on the LRT results.

# ============================================================
# 11. LASSO FEATURE SELECTION
# ============================================================

lasso_data <- train_raw[, c("serious", candidate_features)]

# Stratified repeated 5-fold cross-validation.

set.seed(2026)

fold_indices <- caret::createMultiFolds(
  lasso_data$serious,
  k = 5,
  times = 2
)

lasso_control <- caret::trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 2,
  index = fold_indices,
  classProbs = TRUE,
  summaryFunction = caret::twoClassSummary
)

# Fold-specific preprocessing preserves informative missingness.

lasso_recipe <- recipes::recipe(
  serious ~ .,
  data = lasso_data
) |>
  recipes::step_indicate_na(recipes::all_numeric_predictors()) |>
  recipes::step_impute_median(recipes::all_numeric_predictors()) |>
  recipes::step_novel(recipes::all_nominal_predictors()) |>
  recipes::step_unknown(
    recipes::all_nominal_predictors(),
    new_level = "Missing"
  ) |>
  recipes::step_other(
    recipes::all_nominal_predictors(),
    threshold = 0.01,
    other = "Other"
  ) |>
  recipes::step_dummy(
    recipes::all_nominal_predictors(),
    one_hot = TRUE
  ) |>
  recipes::step_zv(recipes::all_predictors())

# Alpha = 1 corresponds to LASSO regularization.

lasso_grid <- expand.grid(
  alpha = 1,
  lambda = 10^seq(-5, 0, length.out = 100)
)

set.seed(2026)

lasso_model <- caret::train(
  lasso_recipe,
  data = lasso_data,
  method = "glmnet",
  metric = "ROC",
  trControl = lasso_control,
  tuneGrid = lasso_grid,
  standardize = TRUE
)

print(lasso_model$bestTune)

print(
  head(
    lasso_model$results[
      order(-lasso_model$results$ROC),
    ],
    10
  )
)

lasso_coef <- as.matrix(
  coef(
    lasso_model$finalModel,
    s = lasso_model$bestTune$lambda
  )
)

lasso_coef_results <- data.frame(
  feature = rownames(lasso_coef),
  coefficient = as.numeric(lasso_coef)
)

lasso_coef_results <- subset(
  lasso_coef_results,
  feature != "(Intercept)"
)

lasso_coef_results$selected <-
  lasso_coef_results$coefficient != 0

print(lasso_coef_results, row.names = FALSE)

table(lasso_coef_results$selected)

lasso_feature_summary <- do.call(
  rbind,
  lapply(candidate_features, function(v) {
    
    matched <- lasso_coef_results$feature == v |
      startsWith(lasso_coef_results$feature, paste0(v, "_")) |
      lasso_coef_results$feature == paste0("na_ind_", v)
    
    data.frame(
      feature = v,
      n_encoded = sum(matched),
      n_selected = sum(lasso_coef_results$selected[matched]),
      selected = any(lasso_coef_results$selected[matched])
    )
  })
)

print(lasso_feature_summary, row.names = FALSE)

lasso_excluded <- lasso_feature_summary$feature[
  !lasso_feature_summary$selected
]

lasso_excluded

# LASSO achieved a mean CV ROC-AUC of 0.894 at lambda = 0.001048.
# 59 of 76 encoded predictors retained non-zero coefficients.
# Age was the only original predictor not selected.
# All three numerical missingness indicators were retained.
# Age remains a candidate due to its clinical relevance
# and complete availability.


# ============================================================
# 12. RANDOM FOREST VARIABLE IMPORTANCE
# ============================================================

rf_data <- train_raw[, c("serious", candidate_features)]

# Original categorical predictors are retained as factors.

rf_recipe <- recipes::recipe(serious ~ ., data = rf_data) |>
  recipes::step_string2factor(recipes::all_nominal_predictors()) |>
  recipes::step_indicate_na(recipes::all_numeric_predictors()) |>
  recipes::step_impute_median(recipes::all_numeric_predictors()) |>
  recipes::step_unknown(
    recipes::all_nominal_predictors(),
    new_level = "Missing"
  ) |>
  recipes::step_other(
    recipes::all_nominal_predictors(),
    threshold = 0.01,
    other = "Other"
  ) |>
  recipes::step_zv(recipes::all_predictors())

rf_prepared <- recipes::prep(rf_recipe, training = rf_data)

rf_processed <- recipes::bake(
  rf_prepared,
  new_data = NULL
)

# Random Forest importance based on out-of-bag observations.

set.seed(2026)

rf_importance_model <- randomForest::randomForest(
  serious ~ .,
  data = rf_processed,
  ntree = 1000,
  importance = TRUE
)

print(rf_importance_model)

rf_importance <- as.data.frame(
  randomForest::importance(
    rf_importance_model,
    scale = FALSE
  )
)

rf_importance$feature <- rownames(rf_importance)
rownames(rf_importance) <- NULL

rf_importance <- rf_importance[
  order(-rf_importance$MeanDecreaseAccuracy),
  c(
    "feature",
    "Serious",
    "NonSerious",
    "MeanDecreaseAccuracy",
    "MeanDecreaseGini"
  )
]

print(rf_importance, row.names = FALSE)

randomForest::varImpPlot(
  rf_importance_model,
  main = "Random Forest Variable Importance",
  n.var = nrow(rf_importance)
)

# Country, drug identity and reaction count showed the
# highest permutation importance.
# Route and date precision variables were more important
# in Random Forest than in Ridge ablation.
# Missingness indicators contributed predictive information,
# particularly for weight and treatment timing.
# No predictors are excluded solely based on RF importance.

# ============================================================
# 13. CROSS-VALIDATED FEATURE ABLATION
# ============================================================

# Identical resampling and preprocessing across feature sets.

ablation_control <- caret::trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 2,
  index = fold_indices,
  classProbs = TRUE,
  summaryFunction = caret::twoClassSummary,
  savePredictions = "final"
)

ridge_grid <- expand.grid(
  alpha = 0,
  lambda = 10^seq(-5, 1, length.out = 100)
)

fit_ablation_model <- function(features) {
  
  model_data <- train_raw[, c("serious", features)]
  
  model_recipe <- recipes::recipe(
    serious ~ .,
    data = model_data
  ) |>
    recipes::step_indicate_na(
      recipes::all_numeric_predictors()
    ) |>
    recipes::step_impute_median(
      recipes::all_numeric_predictors()
    ) |>
    recipes::step_novel(
      recipes::all_nominal_predictors()
    ) |>
    recipes::step_unknown(
      recipes::all_nominal_predictors(),
      new_level = "Missing"
    ) |>
    recipes::step_other(
      recipes::all_nominal_predictors(),
      threshold = 0.01,
      other = "Other"
    ) |>
    recipes::step_dummy(
      recipes::all_nominal_predictors(),
      one_hot = TRUE
    ) |>
    recipes::step_zv(recipes::all_predictors())
  
  set.seed(2026)
  
  caret::train(
    model_recipe,
    data = model_data,
    method = "glmnet",
    metric = "ROC",
    trControl = ablation_control,
    tuneGrid = ridge_grid,
    standardize = TRUE
  )
}

# Reference model with all 16 candidate predictors.

full_ridge <- fit_ablation_model(candidate_features)

print(full_ridge$bestTune)
print(full_ridge$resample)

full_auc <- mean(full_ridge$resample$ROC)

# Leave-one-feature-out ablation.

ablation_results <- do.call(
  rbind,
  lapply(candidate_features, function(v) {
    
    cat("Removing:", v, "\n")
    
    reduced_model <- fit_ablation_model(
      setdiff(candidate_features, v)
    )
    
    reduced_auc <- mean(reduced_model$resample$ROC)
    
    data.frame(
      removed_feature = v,
      ROC_AUC = reduced_auc,
      ROC_SD = sd(reduced_model$resample$ROC),
      delta_AUC = reduced_auc - full_auc,
      best_lambda = reduced_model$bestTune$lambda
    )
  })
)

ablation_results <- ablation_results[
  order(ablation_results$delta_AUC),
]

print(full_auc)
print(ablation_results, row.names = FALSE)

# The full Ridge model achieved a mean CV ROC-AUC of 0.8917.
# Country, reaction count and drug identity showed the largest
# individual contributions to predictive performance.
# Removing age or start date precision slightly increased AUC.
# No predictors are excluded solely based on individual ablation.

# ============================================================
# 14. FEATURE SET COMPARISON
# ============================================================

# 14.1. Candidate feature sets

technical_features <- c(
  "event_dt_precision",
  "start_dt_precision"
)

redundant_features <- c(
  "weight_kg",
  "event_year"
)

candidate_missingness <- setNames(
  feature_overview$missing_pct,
  feature_overview$feature
)[candidate_features]

ablation_ranked_features <-
  ablation_results$removed_feature[
    order(ablation_results$delta_AUC)
  ]

# RF importance includes the corresponding missingness indicator.

rf_feature_ranking <- do.call(
  rbind,
  lapply(candidate_features, function(v) {
    
    matched <- rf_importance$feature %in%
      c(v, paste0("na_ind_", v))
    
    data.frame(
      feature = v,
      importance = max(
        rf_importance$MeanDecreaseAccuracy[matched]
      )
    )
  })
)

rf_feature_ranking <- rf_feature_ranking[
  order(-rf_feature_ranking$importance),
]

rf_ranked_features <- rf_feature_ranking$feature

domain_informed_features <- c(
  "age_years",
  "sex",
  "malignancy_group",
  "canonical_name",
  "route",
  "dose_form_group",
  "dose_freq",
  "days_from_start_to_event",
  "reaction_count",
  "occr_country",
  "report_year"
)

# Candidate sets reflect data quality, redundancy,
# statistical selection and domain relevance.

comparison_sets <- list(
  
  Full = candidate_features,
  
  LASSO_selected = setdiff(
    candidate_features, lasso_excluded
  ),
  
  Without_technical = setdiff(
    candidate_features, technical_features
  ),
  
  Without_redundant = setdiff(
    candidate_features, redundant_features
  ),
  
  Quality_based = setdiff(
    candidate_features,
    c(technical_features, redundant_features)
  ),
  
  Complete_features = candidate_features[
    candidate_missingness == 0
  ],
  
  Moderate_missingness = candidate_features[
    candidate_missingness <= 50
  ],
  
  Ablation_top_10 = head(ablation_ranked_features, 10),
  
  Ablation_top_7 = head(ablation_ranked_features, 7),
  
  RF_top_10 = head(rf_ranked_features, 10),
  
  RF_top_7 = head(rf_ranked_features, 7),
  
  Domain_informed = domain_informed_features
)

# Identical feature sets are evaluated only once.

set_keys <- vapply(
  comparison_sets,
  function(x) paste(sort(x), collapse = "|"),
  character(1)
)

comparison_sets <- comparison_sets[!duplicated(set_keys)]

stopifnot(
  all(unlist(comparison_sets) %in% candidate_features)
)

feature_membership <- data.frame(
  feature = candidate_features
)

for (nm in names(comparison_sets)) {
  
  feature_membership[[nm]] <-
    candidate_features %in% comparison_sets[[nm]]
}

print(feature_membership, row.names = FALSE)
print(lengths(comparison_sets))

# 14.2. Cross-validation and preprocessing

# All feature sets use identical repeated CV partitions.
# Preprocessing is estimated within each training fold.

comparison_control <- ablation_control
comparison_control$savePredictions <- "final"

make_comparison_recipe <- function(model_data, model_name) {
  
  rec <- recipes::recipe(
    serious ~ ., data = model_data
  )
  
  if (model_name == "Random_Forest") {
    
    rec <- rec |>
      recipes::step_string2factor(
        recipes::all_nominal_predictors()
      )
  }
  
  rec <- rec |>
    recipes::step_indicate_na(
      recipes::all_numeric_predictors()
    ) |>
    recipes::step_impute_median(
      recipes::all_numeric_predictors()
    ) |>
    recipes::step_novel(
      recipes::all_nominal_predictors()
    ) |>
    recipes::step_unknown(
      recipes::all_nominal_predictors(),
      new_level = "Missing"
    ) |>
    recipes::step_other(
      recipes::all_nominal_predictors(),
      threshold = 0.01,
      other = "Other"
    )
  
  if (model_name != "Random_Forest") {
    
    rec <- rec |>
      recipes::step_dummy(
        recipes::all_nominal_predictors(),
        one_hot = TRUE
      )
  }
  
  rec |>
    recipes::step_zv(
      recipes::all_predictors()
    )
}

# 14.3. Ridge and Random Forest modeling

# Hyperparameters are selected by mean CV ROC-AUC.

fit_comparison_model <- function(features, model_name) {
  
  model_data <- train_raw[, c("serious", features)]
  
  model_recipe <- make_comparison_recipe(
    model_data,
    model_name
  )
  
  set.seed(2026)
  
  if (model_name == "Ridge") {
    
    fit <- caret::train(
      model_recipe,
      data = model_data,
      method = "glmnet",
      metric = "ROC",
      trControl = comparison_control,
      tuneGrid = ridge_grid,
      standardize = TRUE
    )
    
  } else {
    
    rf_grid <- expand.grid(
      mtry = seq_len(length(features))
    )
    
    fit <- caret::train(
      model_recipe,
      data = model_data,
      method = "rf",
      metric = "ROC",
      trControl = comparison_control,
      tuneGrid = rf_grid,
      ntree = 500,
      importance = FALSE
    )
  }
  
  list(
    bestTune = fit$bestTune,
    pred = fit$pred,
    tuning_results = fit$results
  )
}

# 14.4. Native XGBoost modeling

xgb_grid <- expand.grid(
  nrounds = c(100, 200, 300),
  max_depth = c(2, 4, 6)
)

fit_xgb_model <- function(features) {
  
  model_data <- train_raw[, c("serious", features)]
  
  predictions <- vector(
    "list",
    length(fold_indices) * nrow(xgb_grid)
  )
  
  cv_scores <- matrix(
    NA_real_,
    nrow = length(fold_indices),
    ncol = nrow(xgb_grid)
  )
  
  counter <- 0L
  
  for (j in seq_along(fold_indices)) {
    
    in_idx <- fold_indices[[j]]
    
    out_idx <- setdiff(
      seq_len(nrow(model_data)),
      in_idx
    )
    
    fold_train <- model_data[in_idx, , drop = FALSE]
    fold_valid <- model_data[out_idx, , drop = FALSE]
    
    rec <- recipes::prep(
      make_comparison_recipe(fold_train, "XGBoost"),
      training = fold_train,
      retain = TRUE
    )
    
    baked_train <- recipes::bake(
      rec, new_data = fold_train
    )
    
    baked_valid <- recipes::bake(
      rec, new_data = fold_valid
    )
    
    x_train <- as.matrix(
      baked_train[, names(baked_train) != "serious"]
    )
    
    x_valid <- as.matrix(
      baked_valid[, names(baked_valid) != "serious"]
    )
    
    storage.mode(x_train) <- "double"
    storage.mode(x_valid) <- "double"
    
    stopifnot(
      all(is.finite(x_train)),
      all(is.finite(x_valid))
    )
    
    y_train <- as.integer(
      fold_train$serious == "Serious"
    )
    
    dtrain <- xgboost::xgb.DMatrix(
      x_train,
      label = y_train
    )
    
    dvalid <- xgboost::xgb.DMatrix(x_valid)
    
    for (g in seq_len(nrow(xgb_grid))) {
      
      set.seed(2026 + j * 100 + g)
      
      booster <- xgboost::xgb.train(
        params = list(
          objective = "binary:logistic",
          eval_metric = "auc",
          max_depth = xgb_grid$max_depth[g],
          eta = 0.1,
          gamma = 0,
          colsample_bytree = 0.8,
          min_child_weight = 1,
          subsample = 0.8,
          nthread = 2
        ),
        data = dtrain,
        nrounds = xgb_grid$nrounds[g],
        verbose = 0
      )
      
      prob <- as.numeric(
        predict(booster, dvalid)
      )
      
      cv_scores[j, g] <- as.numeric(
        pROC::auc(
          pROC::roc(
            fold_valid$serious,
            prob,
            levels = c("NonSerious", "Serious"),
            direction = "<",
            quiet = TRUE
          )
        )
      )
      
      counter <- counter + 1L
      
      predictions[[counter]] <- data.frame(
        grid_id = g,
        Resample = names(fold_indices)[j],
        rowIndex = out_idx,
        obs = fold_valid$serious,
        Serious = prob,
        NonSerious = 1 - prob,
        pred = factor(
          ifelse(
            prob >= 0.5,
            "Serious",
            "NonSerious"
          ),
          levels = c("Serious", "NonSerious")
        )
      )
    }
    
    cat(
      "CV fold", j, "/", length(fold_indices), "\n"
    )
  }
  
  tuning_results <- cbind(
    xgb_grid,
    ROC = colMeans(cv_scores)
  )
  
  best <- which.max(tuning_results$ROC)
  
  all_predictions <- do.call(rbind, predictions)
  
  list(
    bestTune = xgb_grid[best, , drop = FALSE],
    pred = all_predictions[
      all_predictions$grid_id == best,
      ,
      drop = FALSE
    ],
    tuning_results = tuning_results
  )
}

# 14.5. Cross-validated model fitting

# Predictions from the selected hyperparameters are retained
# for all performance metrics.

comparison_models <- list(
  Ridge = list(),
  Random_Forest = list(),
  XGBoost = list()
)

cv_predictions_all <- list(
  Ridge = list(),
  Random_Forest = list(),
  XGBoost = list()
)

for (nm in names(comparison_sets)) {
  
  features <- comparison_sets[[nm]]
  
  for (model_name in names(comparison_models)) {
    
    cat("Fitting:", model_name, nm, "\n")
    
    if (model_name == "Ridge" &&
        nm == "Full" &&
        !is.null(full_ridge$pred) &&
        nrow(full_ridge$pred) > 0) {
      
      fit <- list(
        bestTune = full_ridge$bestTune,
        pred = full_ridge$pred,
        tuning_results = full_ridge$results
      )
      
    } else if (model_name == "XGBoost") {
      
      fit <- fit_xgb_model(features)
      
    } else {
      
      fit <- fit_comparison_model(
        features,
        model_name
      )
    }
    
    comparison_models[[model_name]][[nm]] <- fit
    
    cv_predictions_all[[model_name]][[nm]] <- fit$pred
  }
  
  saveRDS(
    cv_predictions_all,
    file.path(
      "analysis_data",
      "baseline_cv_predictions.rds"
    )
  )
}

prediction_counts <- sapply(
  cv_predictions_all,
  function(models) sapply(models, nrow)
)

print(prediction_counts)

# Each training observation has one validation prediction
# per CV repeat.

stopifnot(
  all(prediction_counts == 2 * nrow(train_raw))
)

stopifnot(
  all(vapply(
    cv_predictions_all,
    function(x) length(x) == length(comparison_sets),
    logical(1)
  ))
)

for (models in cv_predictions_all) {
  
  for (predictions in models) {
    
    stopifnot(
      setequal(
        predictions$Resample,
        names(fold_indices)
      )
    )
    
    for (fold_name in names(fold_indices)) {
      
      expected <- setdiff(
        seq_len(nrow(train_raw)),
        fold_indices[[fold_name]]
      )
      
      observed <- predictions$rowIndex[
        predictions$Resample == fold_name
      ]
      
      stopifnot(
        identical(
          sort(as.integer(observed)),
          sort(as.integer(expected))
        )
      )
    }
  }
}

# 14.6. Performance metrics

# Average precision accounts for tied predicted probabilities.

average_precision <- function(obs, prob) {
  
  positive <- as.integer(obs == "NonSerious")
  
  ord <- order(prob, decreasing = TRUE)
  
  positive <- positive[ord]
  prob <- prob[ord]
  
  endpoints <- which(
    !duplicated(prob, fromLast = TRUE)
  )
  
  tp <- cumsum(positive)[endpoints]
  
  precision <- tp / endpoints
  recall <- tp / sum(positive)
  
  sum(diff(c(0, recall)) * precision)
}

calculate_metrics <- function(d) {
  
  # Serious is the positive class for sensitivity and ROC-AUC.
  # Precision, F1 and AP refer to the NonSerious class.
  
  pred <- factor(
    ifelse(
      d$Serious >= 0.5,
      "Serious",
      "NonSerious"
    ),
    levels = c("Serious", "NonSerious")
  )
  
  obs <- factor(
    d$obs,
    levels = c("Serious", "NonSerious")
  )
  
  tp <- sum(pred == "NonSerious" & obs == "NonSerious")
  fp <- sum(pred == "NonSerious" & obs == "Serious")
  fn <- sum(pred == "Serious" & obs == "NonSerious")
  tn <- sum(pred == "Serious" & obs == "Serious")
  
  sensitivity <- tn / (tn + fp)
  specificity <- tp / (tp + fn)
  
  precision <- if (tp + fp > 0) {
    tp / (tp + fp)
  } else {
    0
  }
  
  data.frame(
    
    ROC_AUC = as.numeric(
      pROC::auc(
        pROC::roc(
          obs,
          d$Serious,
          levels = c("NonSerious", "Serious"),
          direction = "<",
          quiet = TRUE
        )
      )
    ),
    
    Accuracy = (tp + tn) / length(obs),
    
    Sensitivity = sensitivity,
    
    Specificity = specificity,
    
    Balanced_Accuracy = (sensitivity + specificity) / 2,
    
    Precision_NonSerious = precision,
    
    F1_NonSerious = 2 * tp / (2 * tp + fp + fn),
    
    AP_NonSerious = average_precision(
      obs, d$NonSerious
    )
  )
}

metric_names <- c(
  "ROC_AUC",
  "Accuracy",
  "Sensitivity",
  "Specificity",
  "Balanced_Accuracy",
  "Precision_NonSerious",
  "F1_NonSerious",
  "AP_NonSerious"
)

# 14.7. Model and feature set comparison

# Metrics are calculated separately for each validation fold
# and averaged across the repeated CV folds.

fold_metrics <- do.call(
  rbind,
  lapply(names(cv_predictions_all), function(model_name) {
    
    do.call(
      rbind,
      lapply(names(comparison_sets), function(nm) {
        
        predictions <- cv_predictions_all[[model_name]][[nm]]
        
        do.call(
          rbind,
          lapply(
            split(predictions, predictions$Resample),
            function(d) {
              
              data.frame(
                model = model_name,
                feature_set = nm,
                n_features = length(comparison_sets[[nm]]),
                Resample = d$Resample[1],
                calculate_metrics(d)
              )
            }
          )
        )
      })
    )
  })
)

final_comparison <- aggregate(
  fold_metrics[, metric_names],
  by = fold_metrics[, c(
    "model",
    "feature_set",
    "n_features"
  )],
  FUN = mean
)

roc_sd <- aggregate(
  ROC_AUC ~ model + feature_set,
  data = fold_metrics,
  FUN = sd
)

names(roc_sd)[3] <- "ROC_SD"

final_comparison <- merge(
  final_comparison,
  roc_sd,
  by = c("model", "feature_set")
)

final_comparison <- final_comparison[, c(
  "model",
  "feature_set",
  "n_features",
  "ROC_AUC",
  "ROC_SD",
  "Accuracy",
  "Sensitivity",
  "Specificity",
  "Balanced_Accuracy",
  "Precision_NonSerious",
  "F1_NonSerious",
  "AP_NonSerious"
)]

final_comparison <- final_comparison[
  order(
    final_comparison$model,
    -final_comparison$ROC_AUC
  ),
]

rownames(final_comparison) <- NULL

print(
  final_comparison,
  row.names = FALSE,
  digits = 4
)

# Mean performance across algorithms provides a common
# criterion for baseline feature set comparison.

overall_comparison <- aggregate(
  final_comparison[, metric_names],
  by = final_comparison[, c(
    "feature_set",
    "n_features"
  )],
  FUN = mean
)

overall_comparison <- overall_comparison[
  order(-overall_comparison$ROC_AUC),
]

rownames(overall_comparison) <- NULL

print(
  overall_comparison,
  row.names = FALSE,
  digits = 4
)

# ROC-AUC differences among the leading feature sets
# were small.
# Complete_features substantially reduced discrimination.
# Domain_informed did not improve minority-class performance
# compared with RF_top_10.
# CV results are exploratory because feature selection and
# model tuning use the same training data.

# 14.8. Performance visualization

plot_metrics <- c(
  "ROC_AUC",
  "Balanced_Accuracy",
  "F1_NonSerious",
  "AP_NonSerious"
)

plot_data <- do.call(
  rbind,
  lapply(plot_metrics, function(m) {
    
    data.frame(
      model = final_comparison$model,
      feature_set = final_comparison$feature_set,
      metric = m,
      value = final_comparison[[m]]
    )
  })
)

plot_data$feature_set <- factor(
  plot_data$feature_set,
  levels = rev(overall_comparison$feature_set)
)

plot_data$metric <- factor(
  plot_data$metric,
  levels = plot_metrics
)

performance_plot <- ggplot2::ggplot(
  plot_data,
  ggplot2::aes(
    x = feature_set,
    y = value,
    fill = model
  )
) +
  ggplot2::geom_col(
    position = "dodge"
  ) +
  ggplot2::coord_flip() +
  ggplot2::facet_wrap(
    ~ metric,
    scales = "free_x",
    ncol = 2
  ) +
  ggplot2::labs(
    title = "Cross-validated feature set performance",
    x = NULL,
    y = "Mean CV score",
    fill = "Model"
  ) +
  ggplot2::theme_minimal() +
  ggplot2::theme(
    legend.position = "bottom"
  )

print(performance_plot)

complexity_plot <- ggplot2::ggplot(
  overall_comparison,
  ggplot2::aes(
    x = n_features,
    y = ROC_AUC,
    label = feature_set
  )
) +
  ggplot2::geom_point(size = 3) +
  ggrepel::geom_text_repel(
    size = 3,
    seed = 2026
  ) +
  ggplot2::labs(
    title = "Predictive performance and model complexity",
    x = "Number of baseline features",
    y = "Mean ROC-AUC across algorithms"
  ) +
  ggplot2::theme_minimal()

print(complexity_plot)


# ROC curves for the leading feature sets.

leading_sets <- c(
  "Full",
  "RF_top_10",
  "Ablation_top_10",
  "Quality_based",
  "Domain_informed"
)

# Repeated validation probabilities are averaged per observation.
# ROC and PR curves are descriptive and may differ from
# mean fold-level performance metrics.

curve_predictions <- do.call(
  rbind,
  lapply(names(cv_predictions_all), function(model_name) {
    
    do.call(
      rbind,
      lapply(leading_sets, function(nm) {
        
        d <- cv_predictions_all[[model_name]][[nm]]
        
        averaged <- aggregate(
          cbind(Serious, NonSerious) ~ rowIndex + obs,
          data = d,
          FUN = mean
        )
        
        averaged$model <- model_name
        averaged$feature_set <- nm
        
        averaged
      })
    )
  })
)

roc_plot <- ggplot2::ggplot(
  curve_predictions,
  ggplot2::aes(
    d = as.integer(obs == "Serious"),
    m = Serious,
    colour = feature_set
  )
) +
  plotROC::geom_roc(n.cuts = 0) +
  ggplot2::geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    colour = "grey"
  ) +
  ggplot2::facet_wrap(~ model) +
  ggplot2::labs(
    title = "Cross-validated ROC curves",
    x = "False Positive Rate",
    y = "True Positive Rate",
    colour = "Feature set"
  ) +
  ggplot2::theme_minimal() +
  ggplot2::theme(legend.position = "bottom")

print(roc_plot)

# ROC curves largely overlap across the leading feature sets.
# Random Forest and XGBoost show better discrimination than Ridge.

# Precision-recall curves for the minority class.

pr_data <- do.call(
  rbind,
  lapply(names(cv_predictions_all), function(model_name) {
    
    do.call(
      rbind,
      lapply(leading_sets, function(nm) {
        
        d <- subset(
          curve_predictions,
          model == model_name & feature_set == nm
        )
        
        d <- d[order(-d$NonSerious), ]
        
        positive <- as.integer(d$obs == "NonSerious")
        
        endpoints <- which(
          !duplicated(d$NonSerious, fromLast = TRUE)
        )
        
        tp <- cumsum(positive)[endpoints]
        
        data.frame(
          model = model_name,
          feature_set = nm,
          Recall = c(0, tp / sum(positive)),
          Precision = c(1, tp / endpoints)
        )
      })
    )
  })
)

pr_plot <- ggplot2::ggplot(
  pr_data,
  ggplot2::aes(
    x = Recall,
    y = Precision,
    colour = feature_set
  )
) +
  ggplot2::geom_step(direction = "vh") +
  ggplot2::geom_hline(
    yintercept = mean(train_raw$serious == "NonSerious"),
    linetype = "dashed",
    colour = "grey"
  ) +
  ggplot2::facet_wrap(~ model) +
  ggplot2::labs(
    title = "Minority-class precision-recall curves",
    x = "Recall",
    y = "Precision",
    colour = "Feature set"
  ) +
  ggplot2::theme_minimal() +
  ggplot2::theme(legend.position = "bottom")

print(pr_plot)

# RF_top_10 and Ablation_top_10 generally achieve higher
# minority-class precision at low-to-moderate recall
# for Random Forest and XGBoost.
# Differences between feature sets are smaller for Ridge.

# Performance variability across repeated CV folds.

boxplot_metrics <- c(
  "ROC_AUC",
  "Balanced_Accuracy",
  "F1_NonSerious",
  "AP_NonSerious"
)

boxplot_data <- do.call(
  rbind,
  lapply(boxplot_metrics, function(m) {
    
    d <- subset(
      fold_metrics,
      feature_set %in% leading_sets
    )
    
    data.frame(
      model = d$model,
      feature_set = d$feature_set,
      metric = m,
      value = d[[m]]
    )
  })
)

boxplot_data$metric <- factor(
  boxplot_data$metric,
  levels = boxplot_metrics
)

cv_boxplot <- ggplot2::ggplot(
  boxplot_data,
  ggplot2::aes(
    x = feature_set,
    y = value,
    fill = feature_set
  )
) +
  ggplot2::geom_boxplot() +
  ggplot2::facet_grid(
    metric ~ model,
    scales = "free_y"
  ) +
  ggplot2::labs(
    title = "Performance variability across CV folds",
    x = NULL,
    y = "CV score",
    fill = "Feature set"
  ) +
  ggplot2::theme_minimal() +
  ggplot2::theme(
    axis.text.x = ggplot2::element_blank(),
    axis.ticks.x = ggplot2::element_blank(),
    legend.position = "bottom"
  )

print(cv_boxplot)

# ROC-AUC distributions overlap across the leading feature sets.
# RF_top_10 shows higher median balanced accuracy and minority-class
# F1 for Random Forest and XGBoost.
# No feature set consistently dominates across all models and metrics.

# 14.9. Results export

saveRDS(
  final_comparison,
  file.path(
    "analysis_data",
    "baseline_final_comparison.rds"
  )
)

write.csv(
  final_comparison,
  file.path(
    "analysis_data",
    "baseline_final_comparison.csv"
  ),
  row.names = FALSE
)

write.csv(
  overall_comparison,
  file.path(
    "analysis_data",
    "baseline_overall_comparison.csv"
  ),
  row.names = FALSE
)

write.csv(
  feature_membership,
  file.path(
    "analysis_data",
    "baseline_feature_membership.csv"
  ),
  row.names = FALSE
)

write.csv(
  fold_metrics,
  file.path(
    "analysis_data",
    "baseline_fold_metrics.csv"
  ),
  row.names = FALSE
)

saveRDS(
  list(
    comparison_sets = comparison_sets,
    comparison_models = comparison_models,
    fold_indices = fold_indices,
    train_ids = train_raw$primaryid,
    test_ids = test_raw$primaryid,
    seed = 2026,
    threshold = 0.5
  ),
  file.path(
    "analysis_data",
    "baseline_comparison_metadata.rds"
  )
)

ggplot2::ggsave(
  file.path(
    "analysis_data",
    "baseline_performance.png"
  ),
  performance_plot,
  width = 12,
  height = 9,
  dpi = 300
)

ggplot2::ggsave(
  file.path(
    "analysis_data",
    "baseline_complexity.png"
  ),
  complexity_plot,
  width = 10,
  height = 6,
  dpi = 300
)

ggplot2::ggsave(
  file.path("analysis_data", "baseline_roc_curves.png"),
  roc_plot,
  width = 12,
  height = 6,
  dpi = 300
)

ggplot2::ggsave(
  file.path("analysis_data", "baseline_pr_curves.png"),
  pr_plot,
  width = 12,
  height = 6,
  dpi = 300
)

ggplot2::ggsave(
  file.path("analysis_data", "baseline_cv_boxplots.png"),
  cv_boxplot,
  width = 12,
  height = 9,
  dpi = 300
)

# ============================================================
# 15. FINAL BASELINE FEATURE SELECTION
# ============================================================

baseline_features <- comparison_sets$RF_top_10

stopifnot(
  length(baseline_features) == 10,
  all(baseline_features %in% candidate_features)
)

# RF_top_10 achieved the highest mean accuracy,
# specificity, balanced accuracy, minority-class
# precision, F1 and average precision.
# Its mean ROC-AUC was only 0.0014 below the best set.
# The same baseline predictors are retained for all models.
# Final performance will be evaluated on the independent test set
# in the subsequent modeling stage.

print(baseline_features)

saveRDS(
  baseline_features,
  file.path(
    "analysis_data",
    "baseline_features.rds"
  )
)

# ============================================================
# 16. ADDITIONAL ANALYSIS: AGE CONTRIBUTION
# ============================================================

features_with_age <- unique(
  c(baseline_features, "age_years")
)

features_with_age
length(features_with_age)

# Fit models with age using identical CV folds

age_models <- list(
  Ridge = fit_comparison_model(
    features_with_age, "Ridge"
  ),
  
  Random_Forest = fit_comparison_model(
    features_with_age, "Random_Forest"
  ),
  
  XGBoost = fit_xgb_model(features_with_age)
)

# Calculate fold-level performance metrics

age_fold_metrics <- do.call(
  rbind,
  lapply(names(age_models), function(model_name) {
    
    predictions <- age_models[[model_name]]$pred
    
    do.call(
      rbind,
      lapply(
        split(predictions, predictions$Resample),
        function(d) {
          data.frame(
            model = model_name,
            Resample = d$Resample[1],
            calculate_metrics(d)
          )
        }
      )
    )
  })
)

# Compare performance with and without age

age_comparison <- do.call(
  rbind,
  lapply(names(age_models), function(model_name) {
    
    without_age <- subset(
      final_comparison,
      model == model_name & feature_set == "RF_top_10"
    )
    
    with_age <- subset(
      age_fold_metrics,
      model == model_name
    )
    
    data.frame(
      model = model_name,
      metric = metric_names,
      without_age = as.numeric(
        without_age[1, metric_names]
      ),
      with_age = colMeans(with_age[, metric_names])
    )
  })
)

age_comparison$delta <-
  age_comparison$with_age - age_comparison$without_age

print(age_comparison, row.names = FALSE, digits = 4)

# Visualize the incremental contribution of age

ggplot2::ggplot(
  age_comparison,
  ggplot2::aes(
    x = metric,
    y = delta,
    fill = model
  )
) +
  ggplot2::geom_col(position = "dodge") +
  ggplot2::geom_hline(
    yintercept = 0,
    linetype = "dashed"
  ) +
  ggplot2::coord_flip() +
  ggplot2::labs(
    title = "Incremental predictive contribution of age",
    subtitle = "RF_top_10 + age vs. RF_top_10",
    x = NULL,
    y = "Change in mean CV performance",
    fill = "Model"
  ) +
  ggplot2::theme_minimal()

# Mean performance across three algorithms

age_overall <- aggregate(
  cbind(without_age, with_age, delta) ~ metric,
  data = age_comparison,
  FUN = mean
)

print(age_overall, row.names = FALSE, digits = 4)
