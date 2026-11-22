# 04_classification_models.R — pediatric FAERS report seriousness
# Place this script AND analysis_data_clean.rds in the same project root folder.
# In RStudio, set the working directory to that folder, then run:
# source("04_classification_models.R")
# No 01/02/03 scripts, config.R, functions.R, or raw FAERS files are needed.
# I don't really know if everything's correct, I just tried something, might me incorrect
# install.packages(c("data.table", "caret", "recipes", "glmnet",
#                    "randomForest", "xgboost", "pROC", "ggplot2"))

# ============================================================
# 1. PACKAGE REQUIREMENTS AND REPRODUCIBILITY
# ============================================================

required <- c("data.table", "caret", "recipes", "glmnet", "randomForest",
              "xgboost", "pROC", "ggplot2")
missing_pkgs <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs)) stop("Install missing packages: ", paste(missing_pkgs, collapse = ", "))

# ============================================================
# 2. INPUT DATA AND OUTPUT DIRECTORY
# ============================================================

# Set a fixed random seed to support reproducible partitioning and fitting.
set.seed(2026)
input_file <- "analysis_data_clean.rds"  # FILE IN PROJECT ROOT
if (!file.exists(input_file)) {
  stop("Cannot find ", input_file, " in working directory: ", getwd(),
       "\nUse setwd('path/to/your/project') or RStudio Project before running.")
}
out_dir <- "classification_results"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ============================================================
# 3. LOAD DATA AND VALIDATE REPORT IDENTIFIERS
# ============================================================

raw <- as.data.frame(readRDS(input_file))
# FAERS primaryid may be bit64::integer64, whose internal double storage
# looks like tiny scientific-notation values if exported as ordinary numeric.
# Convert to character BEFORE exporting IDs; do not coerce via as.numeric().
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

# The input contains one row per FAERS report. The binary outcome indicates
# whether seriousness was recorded; it does not independently establish clinical
# severity or predict whether a future patient will experience an adverse event.
# Standard report-level predictors versus additional report/drug descriptors.
# These are operational groups for comparison, NOT a causal or prospective-risk model.
# ============================================================
# 4. DEFINE BASELINE AND EXTENDED FEATURE SETS
# ============================================================

# Baseline variables describe patient demographics, malignancy group,
# reported drug, country and calendar year. These establish a reference model.
base_requested <- c("age_years", "sex", "malignancy_group", "canonical_name",
                    "occr_country", "event_year")
# Extended variables add reporting complexity, treatment characteristics,
# recorded weight and treatment-to-event timing. Comparing feature sets tests
# whether these descriptors add predictive information beyond the baseline.
extra_requested <- c("reaction_count", "indication_count", "weight_kg", "route",
                     "dose_form_group", "dose_freq", "days_from_start_to_event")
base_features <- intersect(base_requested, names(raw))
extra_features <- intersect(extra_requested, names(raw))
if (length(base_features) < 2) stop("Fewer than two baseline variables found; inspect names(raw).")
if (length(extra_features) == 0) stop("No additional predictors found; cannot compare feature sets.")
feature_sets <- list(Baseline = base_features,
                     Extended = unique(c(base_features, extra_features)))
# feature_availability.csv documents which planned variables were present
# in the cleaned dataset; missing planned variables cannot be evaluated.
write.csv(data.frame(feature = c(base_requested, extra_requested),
                     group = c(rep("Baseline", length(base_requested)),
                               rep("Additional", length(extra_requested))),
                     present = c(base_requested, extra_requested) %in% names(raw)),
          file.path(out_dir, "feature_availability.csv"), row.names = FALSE)
message("Baseline: ", paste(base_features, collapse = ", "))
message("Additional: ", paste(extra_features, collapse = ", "))
message("Missing expected columns: ",
        paste(setdiff(c(base_requested, extra_requested), names(raw)), collapse = ", "))

# Only complete reports are classified. Positive class = Serious for ROC/tuning.
# ============================================================
# 5. OUTCOME ENCODING AND TRAIN/TEST PARTITION
# ============================================================

# "Serious" is the positive class for ROC AUC and sensitivity.
# "NonSerious" is the smaller class and is evaluated separately using
# specificity and average precision.
raw$serious <- factor(ifelse(as.character(raw$serious) == "1", "Serious", "NonSerious"),
                      levels = c("Serious", "NonSerious"))
# Stratified 80/20 holdout, identical for every model/feature set.
# Stratification maintains approximately the same outcome distribution
# in training and test data; the test set is reserved for final evaluation.
idx <- caret::createDataPartition(raw$serious, p = 0.8, list = FALSE)
train_raw <- raw[idx, , drop = FALSE]
test_raw <- raw[-idx, , drop = FALSE]
if (length(unique(train_raw$serious)) < 2 || length(unique(test_raw$serious)) < 2) {
  stop("Both outcome classes are required in train and test.")
}
# data_partition.csv records which report belongs to the training or
# held-out test partition; it supports reproducibility, not model performance.
# IDs are metadata and must not be included as model predictors.
data.table::fwrite(data.frame(
  primaryid = c(train_raw$primaryid, test_raw$primaryid),
  partition = c(rep("train", nrow(train_raw)), rep("test", nrow(test_raw)))),
  file.path(out_dir, "data_partition.csv"), quote = TRUE)

# Common repeated stratified folds, generated once and shared by all six fits.
# ============================================================
# 6. CROSS-VALIDATION DESIGN
# ============================================================

set.seed(2026)
# Two repeats of five-fold CV produce ten validation splits for tuning.
# Fold-wise scores estimate performance within the training sample; the
# held-out test set is evaluated only after tuning is complete.
fold_indices <- caret::createMultiFolds(train_raw$serious, k = 5, times = 2)
# All models use the same training folds for comparable tuning results.
control <- caret::trainControl(method = "repeatedcv", number = 5, repeats = 2,
                              index = fold_indices, classProbs = TRUE,
                              summaryFunction = caret::twoClassSummary,
                              savePredictions = "final", allowParallel = FALSE)

# Recipes are fitted *inside each CV training fold*: avoid preprocessing leakage.
# Numeric missingness indicators are created before training-fold median imputation.
# ============================================================
# 7. CROSS-VALIDATION-SAFE PREPROCESSING
# ============================================================

# Imputation, category handling and dummy encoding are estimated from
# each training fold, preventing validation data from informing preprocessing.
make_recipe <- function(dat) {
  recipes::recipe(serious ~ ., data = dat) |>
    # Missingness indicators let the models assess whether absence of
    # numeric information is predictive, rather than only imputing it.
    recipes::step_indicate_na(
      recipes::all_numeric_predictors()
    ) |>
    # Median imputation replaces missing numeric predictors using training
    # data only; this is not evidence that missing values equal the median.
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
    # model fitting; indicators are not independent clinical diagnoses.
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

# PR AUC computed for minority NonSerious class (scores = 1 - P(Serious)).
# Average precision is the stepwise area under the precision-recall curve.
# ============================================================
# 8. CLASSIFICATION EVALUATION FUNCTIONS
# ============================================================

# Average precision summarizes ranking quality for the minority class.
# Here the positive event for AP is NonSerious, unlike the positive class
# used for the confusion matrix. Larger AP means better precision-recall
# ranking for the relatively uncommon non-serious reports.
average_precision <- function(truth_positive, scores) {
  ord <- order(scores, decreasing = TRUE)
  y <- as.integer(truth_positive[ord]); n_pos <- sum(y)
  if (!n_pos) return(NA_real_)
  sum((cumsum(y) / seq_along(y))[y == 1]) / n_pos
}

# Select outcome and predictors; keep outcome first for downstream processing.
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


# Native XGBoost: no caret xgbTree wrapper (avoids xgboost 3.x ALTREP error).
# Each validation fold learns its own recipe using only its training portion.
# ============================================================
# 10. NATIVE XGBOOST TRAINING AND TUNING
# ============================================================

# Compare shallow and moderately deep boosted trees with two choices
# of boosting rounds. The selected combination maximizes mean CV ROC AUC.
xgb_grid <- expand.grid(nrounds = c(100L, 200L), max_depth = c(2L, 4L))
# Hyperparameters held constant across XGBoost configurations except depth
# and number of boosting rounds, which are selected by cross-validation.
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
# Fit XGBoost directly to avoid the incompatible caret xgbTree wrapper.
# Validation data are transformed using only fold-specific preprocessing.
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
  # CV ROC AUC measures discrimination: how well predicted scores rank
  # serious above non-serious reports. It does not assess calibration.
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
  # Save native booster in XGBoost's format, preprocessing recipe separately.
  xgboost::xgb.save(booster, file.path(out_dir, paste0("model_", label, "_XGBoost.json")))
  saveRDS(final_recipe, file.path(out_dir, paste0("recipe_", label, "_XGBoost.rds")))
  list(booster = booster, recipe = final_recipe, prob = prob, x_test = x_test,
       tuning = cv_table, best = xgb_grid[best, , drop = FALSE])
}

# ============================================================
# 11. TRAIN AND EVALUATE SIX MODEL CONFIGURATIONS
# ============================================================

models <- list(); scores <- list(); preds <- list(); importance <- list()
# Repeat the same modeling procedure for both predictor sets.
for (set_name in names(feature_sets)) {
  message("\n=== Feature set: ", set_name, " ===")
  tr <- make_data(train_raw, feature_sets[[set_name]])
  te <- make_data(test_raw, feature_sets[[set_name]])
  common <- intersect(names(tr), names(te))
  tr <- tr[, common, drop = FALSE]; te <- te[, common, drop = FALSE]
  # Remove predictors that are entirely absent in TRAIN (not based on test data).
  usable <- vapply(tr[-1], function(x) any(!is.na(x)), logical(1))
  tr <- tr[, c("serious", names(usable)[usable]), drop = FALSE]
  te <- te[, names(tr), drop = FALSE]
  if (ncol(tr) < 3) stop("Too few usable predictors in ", set_name)
  rec <- make_recipe(tr)
  # Modest tuning grids, appropriate for a ~4,115-report dataset.
  # Ridge logistic regression (alpha = 0) provides a regularized linear
  # comparator. Random Forest models nonlinearities and interactions;
  # XGBoost fits sequentially boosted decision trees.
  tuning <- list(
    Logistic = list(method = "glmnet",
                    grid = expand.grid(alpha = 0, lambda = 10^seq(-3, 0, length.out = 8))),
    RandomForest = list(method = "rf",
                        grid = data.frame(mtry = c(2, 5, 10)))
  )
  # Tune native XGBoost using exactly the same folds as caret.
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
    # Apply a fixed probability threshold for descriptive test-set metrics.
    # Threshold selection is not optimized using the held-out test data.
    predicted <- factor(ifelse(prob >= 0.5, "Serious", "NonSerious"),
                        levels = levels(actual))
    # Confusion matrix summarizes decisions at the fixed 0.50 threshold.
    # With class imbalance, high accuracy or serious-case sensitivity can
    # coexist with low specificity for non-serious reports.
    cm <- caret::confusionMatrix(predicted, actual, positive = "Serious")
    roc <- pROC::roc(actual, prob, levels = c("NonSerious", "Serious"),
                     direction = "<", quiet = TRUE)
    tab <- table(predicted, actual)
    # Record discrimination and confusion-matrix statistics for each fit.
    # Metric interpretation (all calculated on the held-out test set):
    # ROC_AUC: threshold-independent ranking of Serious vs NonSerious;
    # PR_AP_nonserious: precision-recall ranking for the minority class;
    # accuracy: fraction of all reports classified correctly at 0.50;
    # balanced_accuracy: mean of sensitivity and specificity;
    # sensitivity_serious: proportion of serious reports correctly flagged;
    # specificity_nonserious: proportion of non-serious reports correctly flagged;
    # TP/FN/TN/FP: counts underlying these threshold-dependent metrics.
    # These metrics describe retrospective classification, not causation.
    scores[[key]] <- data.frame(
      feature_set = set_name, algorithm = algorithm,
      ROC_AUC = as.numeric(pROC::auc(roc)),
      PR_AP_nonserious = average_precision(actual == "NonSerious", 1 - prob),
      accuracy = unname(cm$overall["Accuracy"]),
      balanced_accuracy = unname(cm$byClass["Balanced Accuracy"]),
      sensitivity_serious = unname(cm$byClass["Sensitivity"]),
      specificity_nonserious = unname(cm$byClass["Specificity"]),
      TP_serious = unname(tab["Serious", "Serious"]),
      FN_serious = unname(tab["NonSerious", "Serious"]),
      TN_nonserious = unname(tab["NonSerious", "NonSerious"]),
      FP_serious = unname(tab["Serious", "NonSerious"])
    )
    # classification_predictions.csv permits case-level auditing of the
    # observed label, estimated seriousness probability and 0.50 decision.
    preds[[key]] <- data.frame(primaryid = test_raw$primaryid,
                               observed = as.character(actual),
                               prob_serious = prob,
                               predicted = as.character(predicted),
                               feature_set = set_name, algorithm = algorithm)
    # Tree feature importance summarizes model reliance on predictors.
    # Importance is model-specific and should not be read as causal effect.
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
if (length(importance)) {
  # Importance values from Random Forest and XGBoost are computed by
  # different methods and should not be compared numerically across them.
  data.table::fwrite(data.table::rbindlist(importance, fill = TRUE),
                     file.path(out_dir, "tree_feature_importance.csv"))
}
# Compare Baseline versus Extended ROC AUC within each algorithm to
# assess incremental predictive information. Small differences require
# uncertainty estimates before claiming a reliable improvement.
# Report minority-class performance alongside ROC AUC due to imbalance.
print(metrics)

# XGBoost SHAP on the held-out TEST reports, extended feature set.
# Contributions are on log-odds (margin) scale, NOT causal effects.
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
# XGBoost includes an intercept/bias contribution as the last column.
shap <- shap[, seq_len(ncol(shap) - 1L), drop = FALSE]
colnames(shap) <- colnames(xmat)
# Mean absolute SHAP values summarize magnitude, not direction or causality.
# xgb_extended_shap_summary.csv ranks predictors by average absolute
# contribution across test reports. Larger values indicate stronger typical
# influence, but do not reveal whether a predictor increases/decreases risk.
shap_summary <- data.frame(feature = colnames(shap),
                           mean_absolute_SHAP = colMeans(abs(shap)))
shap_summary <- shap_summary[order(-shap_summary$mean_absolute_SHAP), ]
data.table::fwrite(shap_summary, file.path(out_dir, "xgb_extended_shap_summary.csv"))

# Simple publication-draft graphics; adjust styling after inspecting outputs.
p <- ggplot2::ggplot(head(shap_summary, 20),
                     ggplot2::aes(x = reorder(feature, mean_absolute_SHAP),
                                  y = mean_absolute_SHAP)) +
  ggplot2::geom_col() + ggplot2::coord_flip() +
  ggplot2::labs(x = NULL, y = "Mean absolute SHAP (log-odds)",
                title = "XGBoost (extended): test-set SHAP importance") +
  ggplot2::theme_minimal()
# The chart displays the 20 largest mean absolute SHAP values.
# Country and missingness indicators may capture reporting practices,
# rather than biological mechanisms, and warrant cautious interpretation.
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
# Record R and package versions for reproducibility.
writeLines(capture.output(sessionInfo()),
           file.path(out_dir, "r_session_info.txt"))
message("\nDONE. Results saved to: ", normalizePath(out_dir))
message("Analysis complete. Results and diagnostic outputs are available in the output directory.")
