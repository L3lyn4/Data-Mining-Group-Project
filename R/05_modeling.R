# ============================================================
# CLASSIFICATION: BASELINE VS ALL ENGINEERED FEATURES
# ============================================================

# Objective:
# Evaluate whether the combined inclusion of externally engineered
# pharmacological and regulatory features improves classification
# performance compared with the FAERS-derived baseline.

# This script evaluates all engineered features simultaneously.
# Individual engineered feature comparisons are not performed here.

# Requires analysis_data/analysis_data_engineered.rds.
# Edit base_requested and extra_requested in Section 4
# to revise the feature sets.
# install.packages(c("data.table", "bit64", "caret", "recipes", "glmnet",
#                    "randomForest", "xgboost", "pROC", "ggplot2"))

# ============================================================
# 1. PACKAGES AND REPRODUCIBILITY
# ============================================================

required <- c("data.table", "bit64", "caret", "recipes", "glmnet", "randomForest",
              "xgboost", "pROC", "ggplot2")
missing_pkgs <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs)) stop("Install missing packages: ", paste(missing_pkgs, collapse = ", "))

# ============================================================
# 2. INPUT DATA AND OUTPUT DIRECTORY
# ============================================================

set.seed(2026)
input_file <- file.path("analysis_data", "analysis_data_engineered.rds")
if (!file.exists(input_file)) input_file <- "analysis_data_engineered.rds"
if (!file.exists(input_file)) {
  stop("Cannot find ", input_file, " in working directory: ", getwd(),
       "\nUse setwd('path/to/your/project') or RStudio Project before running.")
}
out_dir <- "classification_baseline_vs_all_EF"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ============================================================
# 3. LOAD DATA AND VALIDATE REPORT IDENTIFIERS
# ============================================================

loadNamespace("bit64")
raw <- as.data.frame(readRDS(input_file))

if (!"primaryid" %in% names(raw)) stop("Missing primaryid")
if (inherits(raw$primaryid, "integer64")) {
  raw$primaryid <- as.character(raw$primaryid)
} else if (is.character(raw$primaryid) || is.factor(raw$primaryid)) {
  raw$primaryid <- as.character(raw$primaryid)
} else {
  warning("primaryid is not integer64/character. Verify original IDs have not lost precision.")
  raw$primaryid <- as.character(raw$primaryid)
}
if (anyNA(raw$primaryid) || any(!nzchar(raw$primaryid))) {
  stop("Missing/empty report identifiers")
}
if (!all(c("primaryid", "serious") %in% names(raw))) {
  stop("The data must contain 'primaryid' and 'serious'. Columns: ",
       paste(names(raw), collapse = ", "))
}
if (anyDuplicated(raw$primaryid)) stop("Duplicate primaryid values: check report-level aggregation.")
if (anyNA(raw$serious) || !all(as.character(raw$serious) %in% c("0", "1"))) {
  stop("Expected a complete binary serious outcome coded 0/1.")
}

# Input contains one row per FAERS report. The binary outcome indicates
# whether seriousness was recorded; it does not independently establish clinical
# severity or predict whether a future patient will experience an adverse event.
# FAERS-derived predictors vs externally engineered features.

# ============================================================
# 4. DEFINE BASELINE AND EXTENDED FEATURE SETS
# ============================================================

# Baseline: FAERS-derived report characteristics, including
# routine transformations.

# Extended: baseline plus all five externally engineered
# pharmacological and regulatory features simultaneously.

# The comparison assesses the collective predictive contribution
# of the engineered features, rather than their individual effects.

# Report year is derived from FDA receipt date, not the event date.
if (!"report_date" %in% names(raw)) stop("Missing report_date")
raw$report_year <- as.integer(format(as.Date(raw$report_date), "%Y"))

# Regulatory approval status as categorical rather than a continuous measure.

if ("pediatric_approval_status" %in% names(raw)) {
  raw$pediatric_approval_status <- factor(raw$pediatric_approval_status)
}

base_requested <- c("age_years", "sex", "malignancy_group", "canonical_name",
                    "occr_country", "report_year", "reaction_count", "indication_count",
                    "route", "dose_form_group", "dose_freq", "days_from_start_to_event")

extra_requested <- c("therapy_type", "pediatric_approval_status", "age_from_approved_age",
                     "years_since_init_marketing_auth", "years_since_pediatric_approval")

# Weight and unstandardized dose measurements are excluded in initial analysis.
# Do not silently omit requested columns, both comparisons must be reproducible.

requested <- c(base_requested, extra_requested)
missing_features <- setdiff(requested, names(raw))
if (length(missing_features)) stop("Missing requested predictors: ", paste(missing_features, collapse = ", "))
base_features <- base_requested
extra_features <- extra_requested
feature_sets <- list(Baseline = base_features,
                     Extended = unique(c(base_features, extra_features)))

# Missingness audit; no outcome-based feature selection is performed here.
write.csv(data.frame(feature = requested,
                     group = c(rep("Baseline", length(base_requested)),
                               rep("Additional", length(extra_requested))),
                     present = TRUE,
                     missing_n = vapply(raw[requested], function(x) sum(is.na(x)), integer(1)),
                     missing_pct = vapply(raw[requested], function(x) mean(is.na(x))*100, numeric(1))),
          file.path(out_dir, "feature_availability.csv"), row.names = FALSE)
message("Baseline: ", paste(base_features, collapse = ", "))
message("Additional: ", paste(extra_features, collapse = ", "))

# Positive class = Serious for ROC/tuning.

# ============================================================
# 5. OUTCOME ENCODING AND TRAIN/TEST PARTITION
# ============================================================

# "Serious" is the positive class for ROC AUC and sensitivity.
# "NonSerious" is the smaller class and is evaluated separately using
# specificity and average precision.
                                        
raw$serious <- factor(ifelse(as.character(raw$serious) == "1", "Serious", "NonSerious"),
                      levels = c("Serious", "NonSerious"))

# Stratified 80/20 holdout, identical for every model/feature set.

idx <- caret::createDataPartition(raw$serious, p = 0.8, list = FALSE)
train_raw <- raw[idx, , drop = FALSE]
test_raw <- raw[-idx, , drop = FALSE]
if (length(unique(train_raw$serious)) < 2 || length(unique(test_raw$serious)) < 2) {
  stop("Both outcome classes are required in train and test.")
}
                                        
# data_partition.csv records which report belongs to the training or
# held-out test partition for reproducibility.
                                        
data.table::fwrite(data.frame(
  primaryid = c(train_raw$primaryid, test_raw$primaryid),
  partition = c(rep("train", nrow(train_raw)), rep("test", nrow(test_raw)))),
  file.path(out_dir, "data_partition.csv"), quote = TRUE)


# ============================================================
# 6. CROSS-VALIDATION
# ============================================================

set.seed(2026)

fold_indices <- caret::createMultiFolds(train_raw$serious, k = 5, times = 2)
# All models use the same training folds for comparable tuning results.
control <- caret::trainControl(method = "repeatedcv", number = 5, repeats = 2,
                              index = fold_indices, classProbs = TRUE,
                              summaryFunction = caret::twoClassSummary,
                              savePredictions = "final", allowParallel = FALSE)

# ============================================================
# 7. CROSS-VALIDATION-SAFE PREPROCESSING
# ============================================================


make_recipe <- function(dat) {
  recipes::recipe(serious ~ ., data = dat) |>
    # Missingness indicators let the models assess whether absence of
    # numeric information is predictive, rather than only imputing it.
    recipes::step_indicate_na(
      recipes::all_numeric_predictors()
    ) |>
    # Regulatory durations/age gaps can be undefined; their missingness indicators
    # distinguish unavailable values from observed values. Median fill is a
    # computational placeholder, not a clinical estimate.
    # Median imputation replaces missing numeric predictors using training
    # data only, not evidence that missing values equal the median.
    recipes::step_impute_median(
      recipes::all_numeric_predictors()
    ) |>
    # Unseen categories and missing categories receive explicit levels,
    # avoiding failures when validation/test reports differ from training.
    recipes::step_novel(
      recipes::all_nominal_predictors(),
      new_level = "Novel"
    ) |>
    recipes::step_unknown(
      recipes::all_nominal_predictors(),
      new_level = "Missing"
    ) |>
    # Rare categorical levels are pooled to reduce sparse indicators.
    recipes::step_other(
      recipes::all_nominal_predictors(),
      threshold = 0.01,
      other = "Other"
    ) |>
    # Convert categorical predictors to numeric indicator columns for
    # model fitting.
    recipes::step_dummy(
      recipes::all_nominal_predictors(),
      one_hot = TRUE
    ) |>
    recipes::step_impute_median(
      recipes::all_numeric_predictors()
    ) |>
    # Drop predictors with zero variance in the training subset.
    recipes::step_zv(
      recipes::all_predictors()
    )
}

# Average precision computed for the minority NonSerious class.
                                        
# ============================================================
# 8. CLASSIFICATION EVALUATION FUNCTIONS
# ============================================================

# Average precision summarizes ranking quality for the minority class.
# Positive event for AP is NonSerious. Larger AP, better precision-recall
# ranking for the relatively uncommon non-serious reports.
average_precision <- function(truth_positive, scores) {
  ord <- order(scores, decreasing = TRUE)
  y <- as.integer(truth_positive[ord]); n_pos <- sum(y)
  if (!n_pos) return(NA_real_)
  ends <- c(which(diff(scores[ord]) != 0), length(y))
  tp <- cumsum(y)[ends]
  sum(diff(c(0, tp)) * tp / ends) / n_pos
}

# ============================================================
# 9. PREPARE MODEL-SPECIFIC DATA
# ============================================================

make_data <- function(data, features) {
  selected <- c("serious", features)
  missing <- setdiff(selected, names(data))
  if (length(missing)) stop("Missing columns: ", paste(missing, collapse = ", "))
  result <- data[, selected, drop = FALSE]
  for (nm in features) {
    if (is.character(result[[nm]]) || is.logical(result[[nm]])) {
      result[[nm]] <- as.factor(result[[nm]])
    }
  }
  result
}


# Native XGBoost
# Each validation fold learns its own recipe using only its training portion.

# ============================================================
# 10. NATIVE XGBOOST TRAINING AND TUNING
# ============================================================

# Shallow and moderately deep boosted trees with two choices
# of boosting rounds.

xgb_grid <- expand.grid(nrounds = c(100L, 200L), max_depth = c(2L, 4L))

# Hyperparameters held constant across XGBoost configurations except depth
# and number of boosting rounds.

xgb_params <- function(depth) list(
  objective = "binary:logistic", eval_metric = "auc",
  eta = 0.05, max_depth = as.integer(depth), gamma = 0,
  colsample_bytree = 0.8, min_child_weight = 3,
  subsample = 0.8, nthread = 1
)
xgb_matrix <- function(prepped_recipe, data) {
  baked <- recipes::bake(prepped_recipe, new_data = data)
  baked$serious <- NULL
  mat <- as.matrix(baked)
  storage.mode(mat) <- "double"
  if (anyNA(mat) || any(!is.finite(mat))) {
    stop("Non-finite XGBoost predictors after preprocessing.")
  }
  mat
}

# Fit XGBoost directly.
fit_native_xgb <- function(tr, te, fold_indices, label) {
  y <- as.integer(tr$serious == "Serious")
  cv_scores <- matrix(NA_real_, nrow = length(fold_indices), ncol = nrow(xgb_grid))
  for (j in seq_along(fold_indices)) {
    in_idx <- fold_indices[[j]]
    out_idx <- setdiff(seq_len(nrow(tr)), in_idx)
    fold_train <- tr[in_idx, , drop = FALSE]
    fold_valid <- tr[out_idx, , drop = FALSE]
    rec_fold <- recipes::prep(make_recipe(fold_train), training = fold_train, retain = TRUE)
    x_train <- xgb_matrix(rec_fold, fold_train)
    x_valid <- xgb_matrix(rec_fold, fold_valid)
    dtrain <- xgboost::xgb.DMatrix(x_train, label = y[in_idx])
    dvalid <- xgboost::xgb.DMatrix(x_valid)
    for (g in seq_len(nrow(xgb_grid))) {
      set.seed(2026 + j * 100L + g)
      booster <- xgboost::xgb.train(
        params = xgb_params(xgb_grid$max_depth[g]),
        data = dtrain, nrounds = xgb_grid$nrounds[g],
        verbose = 0
      )
      pr <- as.numeric(predict(booster, dvalid))
      cv_scores[j, g] <- as.numeric(pROC::auc(
        pROC::roc(fold_valid$serious, pr,
                  levels = c("NonSerious", "Serious"),
                  direction = "<", quiet = TRUE)
      ))
    }
    message("  ", label, " native XGBoost CV fold ", j, "/", length(fold_indices))
  }
  
  # CV ROC AUC measures discrimination, how well predicted scores rank
  # serious above non-serious reports.
  
  mean_auc <- colMeans(cv_scores)
  best <- which.max(mean_auc)
  cv_table <- cbind(xgb_grid, mean_ROC_AUC = mean_auc)
  data.table::fwrite(cv_table, file.path(out_dir, paste0("xgb_cv_", label, ".csv")))
  message("  Selected: nrounds=", xgb_grid$nrounds[best],
          ", max_depth=", xgb_grid$max_depth[best],
          ", CV ROC AUC=", round(mean_auc[best], 4))
  final_recipe <- recipes::prep(make_recipe(tr), training = tr, retain = TRUE)
  x_train <- xgb_matrix(final_recipe, tr)
  x_test <- xgb_matrix(final_recipe, te)
  set.seed(2026)
  booster <- xgboost::xgb.train(
    params = xgb_params(xgb_grid$max_depth[best]),
    data = xgboost::xgb.DMatrix(x_train, label = y),
    nrounds = xgb_grid$nrounds[best], verbose = 0
  )
  
  # Final probabilities are estimates of the recorded Serious class
  # conditional on this reporting dataset, not prospective patient risks.
  prob <- as.numeric(predict(booster, xgboost::xgb.DMatrix(x_test)))

  xgboost::xgb.save(booster, file.path(out_dir, paste0("model_", label, "_XGBoost.json")))
  saveRDS(final_recipe, file.path(out_dir, paste0("recipe_", label, "_XGBoost.rds")))
  list(booster = booster, recipe = final_recipe, prob = prob, x_test = x_test,
       tuning = cv_table, best = xgb_grid[best, , drop = FALSE])
}

# ============================================================
# 11. TRAIN AND EVALUATE SIX MODEL CONFIGURATIONS
# ============================================================

# Train three algorithms for each of the two feature sets:
# 1. Baseline: FAERS-derived predictors only.
# 2. Extended: baseline + all engineered features.
#
# Identical training, validation and evaluation procedures
# are used for both feature sets.
                                        
models <- list(); scores <- list(); preds <- list(); importance <- list()
# The same modeling procedure for both predictor sets.
for (set_name in names(feature_sets)) {
  message("\n=== Feature set: ", set_name, " ===")
  tr <- make_data(train_raw, feature_sets[[set_name]])
  te <- make_data(test_raw, feature_sets[[set_name]])
  common <- intersect(names(tr), names(te))
  tr <- tr[, common, drop = FALSE]; te <- te[, common, drop = FALSE]
  
  # Remove predictors that are entirely absent in TRAIN data.
  
  usable <- vapply(tr[-1], function(x) any(!is.na(x)), logical(1))
  tr <- tr[, c("serious", names(usable)[usable]), drop = FALSE]
  te <- te[, names(tr), drop = FALSE]
  if (ncol(tr) < 3) stop("Too few usable predictors in ", set_name)
  rec <- make_recipe(tr)
                   
  # Ridge logistic regression (alpha = 0) provides a regularized linear
  # comparator. Random Forest models nonlinearities and interactions;
  # XGBoost fits sequentially boosted decision trees.
                   
  tuning <- list(
    Logistic = list(method = "glmnet",
                    grid = expand.grid(alpha = 0, lambda = 10^seq(-3, 0, length.out = 8))),
    RandomForest = list(method = "rf",
                        grid = data.frame(mtry = c(2, 5, 10)))
  )
  
  # Native XGBoost
  
  message("Fitting ", set_name, "_XGBoost (native) ...")
  native_xgb <- fit_native_xgb(tr, te, fold_indices, set_name)
  models[[paste0(set_name, "_XGBoost")]] <- native_xgb
  for (algorithm in c(names(tuning), "XGBoost")) {
    spec <- if (algorithm == "XGBoost") NULL else tuning[[algorithm]]
    key <- paste(set_name, algorithm, sep = "_")
    if (algorithm == "XGBoost") {
      fit <- native_xgb
      prob <- fit$prob
    } else {
      message("Fitting ", key, " ...")
      set.seed(2026)
      args <- list(x = rec, data = tr, method = spec$method,
                   metric = "ROC", trControl = control, tuneGrid = spec$grid)
      if (algorithm == "RandomForest") args$ntree <- 400
      fit <- do.call(caret::train, args)
      models[[key]] <- fit
      prob <- as.numeric(predict(fit, newdata = te, type = "prob")[, "Serious"])
    }
    actual <- te$serious
    
    predicted <- factor(ifelse(prob >= 0.5, "Serious", "NonSerious"),
                        levels = levels(actual))

    # Confusion matrix summarizes decisions at the fixed 0.50 threshold.

    cm <- caret::confusionMatrix(predicted, actual, positive = "Serious")
    roc <- pROC::roc(actual, prob, levels = c("NonSerious", "Serious"),
                     direction = "<", quiet = TRUE)
    tab <- table(predicted, actual)
   
    # Metric interpretation (all calculated on the held-out test set):
    # ROC_AUC: threshold-independent ranking of Serious vs NonSerious;
    # PR_AP_nonserious: precision-recall ranking for the minority class;
    # accuracy: fraction of all reports classified correctly at 0.50;
    # balanced_accuracy: mean of sensitivity and specificity;
    # sensitivity_serious: proportion of serious reports correctly flagged;
    # specificity_nonserious: proportion of non-serious reports correctly flagged;
    # TP/FN/TN/FP: counts underlying these threshold-dependent metrics.
    # F1_nonserious: harmonic mean of precision and recall
    # for the minority NonSerious class.
    
    scores[[key]] <- data.frame(
      feature_set = set_name, algorithm = algorithm,
      ROC_AUC = as.numeric(pROC::auc(roc)),
      PR_AP_nonserious = average_precision(actual == "NonSerious", 1 - prob),
      accuracy = unname(cm$overall["Accuracy"]),
      balanced_accuracy = unname(cm$byClass["Balanced Accuracy"]),
      sensitivity_serious = unname(cm$byClass["Sensitivity"]),
      specificity_nonserious = unname(cm$byClass["Specificity"]),
      F1_nonserious = 2 * tab["NonSerious", "NonSerious"] /
        (2 * tab["NonSerious", "NonSerious"] + tab["NonSerious", "Serious"] + tab["Serious", "NonSerious"]),
      TP_serious = unname(tab["Serious", "Serious"]),
      FN_serious = unname(tab["NonSerious", "Serious"]),
      TN_nonserious = unname(tab["NonSerious", "NonSerious"]),
      FP_serious = unname(tab["Serious", "NonSerious"])
    )
   
    preds[[key]] <- data.frame(primaryid = test_raw$primaryid,
                               observed = as.character(actual),
                               prob_serious = prob,
                               predicted = as.character(predicted),
                               feature_set = set_name, algorithm = algorithm)
    
    # Tree feature importance summarizes model reliance on predictors.
    # Should not be read as causal effect.
    
    if (algorithm == "RandomForest") {
      vi <- caret::varImp(fit)$importance
      importance[[key]] <- data.frame(feature = rownames(vi), vi,
                                       feature_set = set_name,
                                       algorithm = algorithm, row.names = NULL)
    }
    if (algorithm == "XGBoost") {
      vi <- xgboost::xgb.importance(model = fit$booster)
      if (nrow(vi)) {
        importance[[key]] <- data.frame(
          feature = vi$Feature, Overall = vi$Gain,
          feature_set = set_name, algorithm = algorithm)
      }
    } else {
      saveRDS(fit, file.path(out_dir, paste0("model_", key, ".rds")))
    }
  }
}


# ============================================================
# 12. EXPORT MODEL PERFORMANCE AND PREDICTIONS
# ============================================================

metrics <- data.table::rbindlist(scores, fill = TRUE)
predictions <- data.table::rbindlist(preds, fill = TRUE)
data.table::fwrite(metrics, file.path(out_dir, "classification_metrics.csv"))
data.table::fwrite(predictions, file.path(out_dir, "classification_predictions.csv"))
comparison <- merge(as.data.frame(metrics[feature_set == "Baseline"]),
                    as.data.frame(metrics[feature_set == "Extended"]),
                    by = "algorithm", suffixes = c("_baseline", "_extended"))
for (metric in c("ROC_AUC", "PR_AP_nonserious", "balanced_accuracy", "F1_nonserious", "specificity_nonserious")) {
  comparison[[paste0("delta_", metric)]] <- comparison[[paste0(metric, "_extended")]] - comparison[[paste0(metric, "_baseline")]]
}
data.table::fwrite(comparison, file.path(out_dir, "baseline_extended_comparison.csv"))
if (length(importance)) {
  # Importance values from Random Forest and XGBoost are computed by
  # different methods and should not be compared numerically across them.
  data.table::fwrite(data.table::rbindlist(importance, fill = TRUE),
                     file.path(out_dir, "tree_feature_importance.csv"))
}

# ============================================================
# 13. XGBOOST SHAP FEATURE IMPORTANCE
# ============================================================

xgb_fit <- models[["Extended_XGBoost"]]
xmat <- xgb_fit$x_test

# SHAP contributions explain individual model predictions relative to a
# reference prediction on the log-odds scale; they do not imply causality.

shap <- predict(xgb_fit$booster,
                newdata = xgboost::xgb.DMatrix(xmat),
                predcontrib = TRUE)
shap <- as.matrix(shap)

shap <- shap[, seq_len(ncol(shap) - 1L), drop = FALSE]
colnames(shap) <- colnames(xmat)

# Mean absolute SHAP values summarize magnitude, not direction or causality.
# xgb_extended_shap_summary.csv ranks predictors by average absolute
# contribution across test reports. Larger values indicate stronger typical
# influence, do not reveal whether a predictor increases/decreases risk.
shap_summary <- data.frame(feature = colnames(shap),
                           mean_absolute_SHAP = colMeans(abs(shap)))
shap_summary <- shap_summary[order(-shap_summary$mean_absolute_SHAP), ]
data.table::fwrite(shap_summary, file.path(out_dir, "xgb_extended_shap_summary.csv"))

# Graphics
p <- ggplot2::ggplot(head(shap_summary, 20),
                     ggplot2::aes(x = reorder(feature, mean_absolute_SHAP),
                                  y = mean_absolute_SHAP)) +
  ggplot2::geom_col() + ggplot2::coord_flip() +
  ggplot2::labs(x = NULL, y = "Mean absolute SHAP (log-odds)",
                title = "XGBoost (extended): test-set SHAP importance") +
  ggplot2::theme_minimal()
# The chart displays the 20 largest mean absolute SHAP values.
ggplot2::ggsave(file.path(out_dir, "xgb_extended_shap_importance.png"),
                p, width = 9, height = 6, dpi = 300)

# ============================================================
# 14. SAVE ANALYSIS METADATA AND SESSION INFORMATION
# ============================================================

# analysis_metadata.rds stores predictor definitions, report partitions,
# CV fold indices, seeds, class coding and tuning grids so others can
# reproduce the modeling design.
saveRDS(list(features = feature_sets, train_ids = train_raw$primaryid,
             test_ids = test_raw$primaryid, seed = 2026,
             folds = fold_indices, train_n = nrow(train_raw),
             test_n = nrow(test_raw),
             positive_class = "Serious", classification_threshold = 0.5,
             xgb_grid = xgb_grid,
             logistic_grid = tuning$Logistic$grid,
             rf_grid = tuning$RandomForest$grid),
        file.path(out_dir, "analysis_metadata.rds"))

writeLines(capture.output(sessionInfo()),
           file.path(out_dir, "r_session_info.txt"))
message("\nDONE. Results saved to: ", normalizePath(out_dir))
message("Analysis complete. Results and diagnostic outputs are available in the output directory.")
