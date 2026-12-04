# ============================================================
# BASELINE FEATURE SELECTION
# ============================================================

# Objective:
# Identify and justify a suitable set of FAERS-derived
# baseline predictors for report seriousness classification.

# ============================================================
# 1. PACKAGES AND REPRODUCIBILITY
# ============================================================

required <- c("data.table", "bit64", "caret")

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

if (!requireNamespace("car", quietly = TRUE)) {
  install.packages("car")
}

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

required_lasso <- c("recipes", "glmnet", "pROC")

missing_pkgs <- required_lasso[
  !vapply(required_lasso, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_pkgs)) {
  stop("Install missing packages: ", paste(missing_pkgs, collapse = ", "))
}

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

required_rf <- c("randomForest", "recipes")

missing_pkgs <- required_rf[
  !vapply(required_rf, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_pkgs)) {
  stop("Install missing packages: ", paste(missing_pkgs, collapse = ", "))
}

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
  summaryFunction = caret::twoClassSummary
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

ablation_ranked_features <- ablation_results$removed_feature[
  order(ablation_results$delta_AUC)
]

# RF ranking accounts for both original predictors
# and their numerical missingness indicators.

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

print(rf_feature_ranking, row.names = FALSE)

# Candidate sets reflect data quality, predictor redundancy,
# LASSO selection, ablation and RF permutation importance.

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
  
  RF_top_7 = head(rf_ranked_features, 7)
)

# Identical feature sets are evaluated only once.

set_keys <- vapply(
  comparison_sets,
  function(x) paste(sort(x), collapse = "|"),
  character(1)
)

comparison_sets <- comparison_sets[!duplicated(set_keys)]

print(comparison_sets)
print(lengths(comparison_sets))


# 14.2. Random Forest modeling function

# RF preprocessing is estimated separately within each CV fold.

fit_rf_model <- function(features) {
  
  model_data <- train_raw[, c("serious", features)]
  
  model_recipe <- recipes::recipe(
    serious ~ ., data = model_data
  ) |>
    recipes::step_string2factor(
      recipes::all_nominal_predictors()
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
    recipes::step_zv(
      recipes::all_predictors()
    )
  
  rf_grid <- expand.grid(
    mtry = seq_len(length(features))
  )
  
  set.seed(2026)
  
  caret::train(
    model_recipe,
    data = model_data,
    method = "rf",
    metric = "ROC",
    trControl = ablation_control,
    tuneGrid = rf_grid,
    ntree = 500,
    importance = FALSE
  )
}


# 14.3. Cross-validated model comparison

# Ridge and Random Forest use identical training partitions
# and repeated CV folds across all candidate feature sets.

comparison_models <- list(
  Ridge = list(Full = full_ridge),
  Random_Forest = list()
)

for (nm in names(comparison_sets)) {
  
  if (nm != "Full") {
    
    cat("Fitting Ridge:", nm, "\n")
    
    comparison_models$Ridge[[nm]] <-
      fit_ablation_model(comparison_sets[[nm]])
  }
  
  cat("Fitting Random Forest:", nm, "\n")
  
  comparison_models$Random_Forest[[nm]] <-
    fit_rf_model(comparison_sets[[nm]])
}


# 14.4. Performance comparison

feature_set_results <- do.call(
  rbind,
  lapply(names(comparison_models), function(model_name) {
    
    do.call(
      rbind,
      lapply(names(comparison_models[[model_name]]), function(nm) {
        
        fit <- comparison_models[[model_name]][[nm]]
        
        data.frame(
          model = model_name,
          feature_set = nm,
          n_features = length(comparison_sets[[nm]]),
          ROC_AUC = mean(fit$resample$ROC),
          ROC_SD = sd(fit$resample$ROC),
          Sensitivity = mean(fit$resample$Sens),
          Specificity = mean(fit$resample$Spec)
        )
      })
    )
  })
)

feature_set_results$Balanced_Accuracy <- (
  feature_set_results$Sensitivity +
    feature_set_results$Specificity
) / 2

feature_set_results$delta_vs_full <- NA_real_
feature_set_results$delta_vs_best <- NA_real_

# Performance differences are calculated within each algorithm.

for (model_name in unique(feature_set_results$model)) {
  
  idx <- feature_set_results$model == model_name
  
  model_full_auc <- feature_set_results$ROC_AUC[
    idx & feature_set_results$feature_set == "Full"
  ]
  
  model_best_auc <- max(
    feature_set_results$ROC_AUC[idx]
  )
  
  feature_set_results$delta_vs_full[idx] <-
    feature_set_results$ROC_AUC[idx] - model_full_auc
  
  feature_set_results$delta_vs_best[idx] <-
    feature_set_results$ROC_AUC[idx] - model_best_auc
}

feature_set_results <- feature_set_results[
  order(
    feature_set_results$model,
    -feature_set_results$ROC_AUC
  ),
]

rownames(feature_set_results) <- NULL

print(feature_set_results, row.names = FALSE)


# 14.5. Combined feature set comparison

ridge_results <- subset(
  feature_set_results,
  model == "Ridge",
  select = c(
    feature_set, n_features, ROC_AUC,
    Balanced_Accuracy, Specificity
  )
)

rf_results <- subset(
  feature_set_results,
  model == "Random_Forest",
  select = c(
    feature_set, n_features, ROC_AUC,
    Balanced_Accuracy, Specificity
  )
)

combined_results <- merge(
  ridge_results,
  rf_results,
  by = c("feature_set", "n_features"),
  suffixes = c("_Ridge", "_RF")
)

combined_results$Mean_ROC_AUC <- (
  combined_results$ROC_AUC_Ridge +
    combined_results$ROC_AUC_RF
) / 2

combined_results$Mean_Balanced_Accuracy <- (
  combined_results$Balanced_Accuracy_Ridge +
    combined_results$Balanced_Accuracy_RF
) / 2

combined_results <- combined_results[
  order(-combined_results$Mean_ROC_AUC),
]

print(combined_results, row.names = FALSE)


# 14.6. Performance visualization

plot_results <- combined_results[
  order(combined_results$Mean_ROC_AUC),
]

par(mar = c(5, 12, 4, 2))

barplot(
  t(as.matrix(
    plot_results[, c("ROC_AUC_Ridge", "ROC_AUC_RF")]
  )),
  beside = TRUE,
  horiz = TRUE,
  names.arg = plot_results$feature_set,
  las = 1,
  col = c("steelblue", "darkseagreen"),
  xlim = c(0, 1),
  xlab = "Mean CV ROC-AUC",
  main = "Feature Set Performance by Model",
  legend.text = c("Ridge", "Random Forest"),
  args.legend = list(
    x = "bottomright",
    bty = "n"
  )
)

par(mar = c(5.1, 4.1, 4.1, 2.1))


# 14.7. Predictive performance and model complexity

plot(
  combined_results$n_features,
  combined_results$Mean_ROC_AUC,
  pch = 19,
  xlab = "Number of predictors",
  ylab = "Mean ROC-AUC across models",
  main = "Feature Set Performance and Complexity",
  ylim = extendrange(
    combined_results$Mean_ROC_AUC,
    f = 0.15
  )
)

text(
  combined_results$n_features,
  combined_results$Mean_ROC_AUC,
  labels = combined_results$feature_set,
  pos = 3,
  cex = 0.7
)

abline(
  h = combined_results$Mean_ROC_AUC[
    combined_results$feature_set == "Full"
  ],
  lty = 2,
  col = "grey50"
)


# 14.8. Save intermediate modeling results

saveRDS(
  list(
    comparison_sets = comparison_sets,
    comparison_models = comparison_models,
    feature_set_results = feature_set_results,
    combined_results = combined_results,
    fold_indices = fold_indices,
    train_ids = train_raw$primaryid
  ),
  file.path(
    "analysis_data",
    "baseline_comparison_intermediate.rds"
  )
)

# 14.9. XGBoost modeling

xgb_grid <- expand.grid(
  nrounds = c(100, 200, 300),
  max_depth = c(2, 4, 6)
)

fit_xgb_model <- function(features) {
  
  model_data <- train_raw[, c("serious", features)]
  
  model_recipe <- recipes::recipe(
    serious ~ ., data = model_data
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
    recipes::step_zv(
      recipes::all_predictors()
    )
  
  cv_predictions <- list()
  
  # Preprocessing and model fitting are performed
  # separately within each CV fold.
  
  for (j in seq_along(fold_indices)) {
    
    in_idx <- fold_indices[[j]]
    out_idx <- setdiff(seq_len(nrow(model_data)), in_idx)
    
    fold_train <- model_data[in_idx, , drop = FALSE]
    fold_valid <- model_data[out_idx, , drop = FALSE]
    
    rec_fold <- recipes::prep(
      model_recipe,
      training = fold_train
    )
    
    x_train <- as.matrix(
      recipes::bake(
        rec_fold,
        new_data = fold_train,
        recipes::all_predictors()
      )
    )
    
    x_valid <- as.matrix(
      recipes::bake(
        rec_fold,
        new_data = fold_valid,
        recipes::all_predictors()
      )
    )
    
    y_train <- as.integer(fold_train$serious == "Serious")
    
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
      
      cv_predictions[[length(cv_predictions) + 1L]] <-
        data.frame(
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
    
    cat("  CV fold", j, "/", length(fold_indices), "\n")
  }
  
  cv_predictions <- do.call(rbind, cv_predictions)
  
  cv_scores <- do.call(
    rbind,
    lapply(
      split(
        cv_predictions,
        list(
          cv_predictions$grid_id,
          cv_predictions$Resample
        ),
        drop = TRUE
      ),
      function(d) {
        
        cm <- caret::confusionMatrix(
          d$pred,
          d$obs,
          positive = "Serious"
        )
        
        data.frame(
          grid_id = d$grid_id[1],
          Resample = d$Resample[1],
          ROC = as.numeric(
            pROC::auc(
              pROC::roc(
                d$obs,
                d$Serious,
                levels = c("NonSerious", "Serious"),
                direction = "<",
                quiet = TRUE
              )
            )
          ),
          Sens = unname(cm$byClass["Sensitivity"]),
          Spec = unname(cm$byClass["Specificity"])
        )
      }
    )
  )
  
  tuning_results <- aggregate(
    ROC ~ grid_id,
    data = cv_scores,
    FUN = mean
  )
  
  best_id <- tuning_results$grid_id[
    which.max(tuning_results$ROC)
  ]
  
  list(
    bestTune = xgb_grid[best_id, , drop = FALSE],
    resample = cv_scores[
      cv_scores$grid_id == best_id,
    ],
    pred = cv_predictions[
      cv_predictions$grid_id == best_id,
    ],
    tuning_results = merge(
      data.frame(
        grid_id = seq_len(nrow(xgb_grid)),
        xgb_grid
      ),
      tuning_results,
      by = "grid_id"
    )
  )
}

comparison_models$XGBoost <- list()

for (nm in names(comparison_sets)) {
  
  cat("Fitting XGBoost:", nm, "\n")
  
  comparison_models$XGBoost[[nm]] <-
    fit_xgb_model(comparison_sets[[nm]])
  
  saveRDS(
    comparison_models$XGBoost,
    file.path(
      "analysis_data",
      "baseline_xgboost_models.rds"
    )
  )
}


# 14.10. XGBoost performance

xgb_results <- do.call(
  rbind,
  lapply(names(comparison_models$XGBoost), function(nm) {
    
    fit <- comparison_models$XGBoost[[nm]]
    
    data.frame(
      model = "XGBoost",
      feature_set = nm,
      n_features = length(comparison_sets[[nm]]),
      ROC_AUC = mean(fit$resample$ROC),
      ROC_SD = sd(fit$resample$ROC),
      Sensitivity = mean(fit$resample$Sens),
      Specificity = mean(fit$resample$Spec)
    )
  })
)

xgb_results$Balanced_Accuracy <- (
  xgb_results$Sensitivity +
    xgb_results$Specificity
) / 2

xgb_results$delta_vs_full <-
  xgb_results$ROC_AUC -
  xgb_results$ROC_AUC[
    xgb_results$feature_set == "Full"
  ]

xgb_results$delta_vs_best <-
  xgb_results$ROC_AUC -
  max(xgb_results$ROC_AUC)

xgb_results <- xgb_results[
  order(-xgb_results$ROC_AUC),
]

print(xgb_results, row.names = FALSE)

# 14.11. Cross-validated predictions

prediction_control <- ablation_control
prediction_control$savePredictions <- "final"

fit_cv_predictions <- function(features, model_name, best_tune) {
  
  model_data <- train_raw[, c("serious", features)]
  
  model_recipe <- recipes::recipe(
    serious ~ ., data = model_data
  )
  
  if (model_name == "Random_Forest") {
    model_recipe <- model_recipe |>
      recipes::step_string2factor(
        recipes::all_nominal_predictors()
      )
  }
  
  model_recipe <- model_recipe |>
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
  
  if (model_name == "Ridge") {
    model_recipe <- model_recipe |>
      recipes::step_dummy(
        recipes::all_nominal_predictors(),
        one_hot = TRUE
      )
  }
  
  model_recipe <- model_recipe |>
    recipes::step_zv(
      recipes::all_predictors()
    )
  
  set.seed(2026)
  
  if (model_name == "Ridge") {
    
    fit <- caret::train(
      model_recipe,
      data = model_data,
      method = "glmnet",
      metric = "ROC",
      trControl = prediction_control,
      tuneGrid = best_tune,
      standardize = TRUE
    )
    
  } else {
    
    fit <- caret::train(
      model_recipe,
      data = model_data,
      method = "rf",
      metric = "ROC",
      trControl = prediction_control,
      tuneGrid = best_tune,
      ntree = 500,
      importance = FALSE
    )
  }
  
  fit$pred
}

# Previously selected hyperparameters are fixed.
# The original repeated CV partitions are retained.

cv_predictions_all <- list(
  Ridge = list(),
  Random_Forest = list(),
  XGBoost = list()
)

for (model_name in names(cv_predictions_all)) {
  
  for (nm in names(comparison_sets)) {
    
    fit <- comparison_models[[model_name]][[nm]]
    
    if (!is.null(fit$pred) && nrow(fit$pred) > 0) {
      
      cat("Using saved predictions:", model_name, nm, "\n")
      
      cv_predictions_all[[model_name]][[nm]] <- fit$pred
      
    } else {
      
      cat("Refitting:", model_name, nm, "\n")
      
      cv_predictions_all[[model_name]][[nm]] <-
        fit_cv_predictions(
          features = comparison_sets[[nm]],
          model_name = model_name,
          best_tune = fit$bestTune
        )
    }
    
    saveRDS(
      cv_predictions_all,
      file.path(
        "analysis_data",
        "baseline_cv_predictions.rds"
      )
    )
  }
}

prediction_counts <- sapply(
  cv_predictions_all,
  function(models) sapply(models, nrow)
)

print(prediction_counts)

# 14.12. Comprehensive model evaluation

average_precision <- function(obs, prob) {
  
  positive <- as.integer(obs == "NonSerious")
  
  ord <- order(prob, decreasing = TRUE)
  
  positive <- positive[ord]
  prob <- prob[ord]
  
  endpoints <- which(!duplicated(prob, fromLast = TRUE))
  
  tp <- cumsum(positive)[endpoints]
  
  precision <- tp / endpoints
  recall <- tp / sum(positive)
  
  sum(diff(c(0, recall)) * precision)
}

calculate_metrics <- function(d) {
  
  # A common classification threshold of 0.5 is retained.
  # Minority-class metrics refer to NonSerious reports.
  
  pred <- factor(
    ifelse(d$Serious >= 0.5, "Serious", "NonSerious"),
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
    AP_NonSerious = average_precision(obs, d$NonSerious)
  )
}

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

# 14.13. Overall feature set comparison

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

write.csv(
  overall_comparison,
  file.path(
    "analysis_data",
    "baseline_overall_comparison.csv"
  ),
  row.names = FALSE
)

# ROC-AUC differences among the leading feature sets
# were small.
# RF_top_10 achieved the highest mean balanced accuracy,
# minority-class F1 and average precision.

# RF_top_10 achieved the highest mean accuracy,
# specificity, balanced accuracy, minority-class
# precision, F1 and average precision.
# Its mean ROC-AUC was only 0.0016 below Ablation_top_10.

# 14.14. Comparison of leading feature sets

leading_sets <- c(
  "Full",
  "Ablation_top_10",
  "RF_top_10",
  "LASSO_selected"
)

feature_membership <- data.frame(
  feature = candidate_features
)

for (nm in leading_sets) {
  feature_membership[[nm]] <-
    candidate_features %in% comparison_sets[[nm]]
}

print(feature_membership, row.names = FALSE)

print(comparison_sets$RF_top_10)

print(comparison_sets$Ablation_top_10)

print(setdiff(
  comparison_sets$RF_top_10,
  comparison_sets$Ablation_top_10
))

print(setdiff(
  comparison_sets$Ablation_top_10,
  comparison_sets$RF_top_10
))

# 14.15. Domain-informed feature set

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

comparison_sets$Domain_informed <-
  domain_informed_features

# Predictive performance and domain relevance
# are jointly considered in baseline feature selection.

print(domain_informed_features)




# 14.16. Domain-informed model evaluation

comparison_models$Ridge$Domain_informed <-
  fit_ablation_model(domain_informed_features)

comparison_models$Random_Forest$Domain_informed <-
  fit_rf_model(domain_informed_features)

comparison_models$XGBoost$Domain_informed <-
  fit_xgb_model(domain_informed_features)

for (model_name in names(cv_predictions_all)) {
  
  fit <- comparison_models[[model_name]]$Domain_informed
  
  if (!is.null(fit$pred) && nrow(fit$pred) > 0) {
    
    cv_predictions_all[[model_name]]$Domain_informed <-
      fit$pred
    
  } else {
    
    cv_predictions_all[[model_name]]$Domain_informed <-
      fit_cv_predictions(
        features = domain_informed_features,
        model_name = model_name,
        best_tune = fit$bestTune
      )
  }
}

saveRDS(
  cv_predictions_all,
  file.path(
    "analysis_data",
    "baseline_cv_predictions.rds"
  )
)

# 14.17. Updated feature set comparison

domain_fold_metrics <- do.call(
  rbind,
  lapply(names(cv_predictions_all), function(model_name) {
    
    predictions <-
      cv_predictions_all[[model_name]]$Domain_informed
    
    do.call(
      rbind,
      lapply(
        split(predictions, predictions$Resample),
        function(d) {
          
          data.frame(
            model = model_name,
            feature_set = "Domain_informed",
            n_features = length(domain_informed_features),
            Resample = d$Resample[1],
            calculate_metrics(d)
          )
        }
      )
    )
  })
)

fold_metrics <- rbind(
  subset(fold_metrics, feature_set != "Domain_informed"),
  domain_fold_metrics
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
  subset(
    final_comparison,
    feature_set == "Domain_informed"
  ),
  row.names = FALSE,
  digits = 4
)

print(
  overall_comparison,
  row.names = FALSE,
  digits = 4
)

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