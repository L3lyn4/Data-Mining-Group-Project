# ============================================================
# 1. PACKAGES AND SETTINGS
# ============================================================

library(data.table)
library(bit64)
library(caret)
library(recipes)
library(glmnet)
library(randomForest)
library(xgboost)
library(pROC)
library(ggplot2)

set.seed(2026)

# ============================================================
# 2. DATA AND PREVIOUS RESULTS LOADING
# ============================================================

ef_data <- as.data.frame(
  readRDS("analysis_data/analysis_data_engineered.rds")
)

baseline_features <- readRDS(
  "analysis_data/baseline_features.rds"
)

partition <- readRDS(
  "analysis_data/data_partition.rds"
)

baseline_metadata <- readRDS(
  "analysis_data/baseline_comparison_metadata.rds"
)

individual_dir <- "analysis_data/classification_individual_EF"

individual_metadata <- readRDS(
  file.path(individual_dir, "individual_ef_metadata.rds")
)

individual_predictions <- readRDS(
  file.path(individual_dir, "individual_ef_cv_predictions.rds")
)

individual_models <- readRDS(
  file.path(individual_dir, "individual_ef_model_results.rds")
)

individual_comparison <- read.csv(
  file.path(individual_dir, "individual_ef_comparison.csv")
)

individual_overall_delta <- read.csv(
  file.path(individual_dir, "individual_ef_overall_delta.csv")
)

print(dim(ef_data))
print(baseline_features)
print(names(individual_metadata))
print(lapply(individual_predictions, names))
print(individual_overall_delta)

# ============================================================
# 3. DATA PREPARATION
# ============================================================

ef_data$malignancy_group <- NULL

ef_data$primaryid <- as.character(ef_data$primaryid)

stopifnot(
  !anyDuplicated(ef_data$primaryid),
  all(ef_data$serious %in% c(0, 1))
)

ef_data$report_date <- as.Date(
  as.character(ef_data$fda_dt),
  format = "%Y%m%d"
)

ef_data$report_year <- as.integer(
  format(ef_data$report_date, "%Y")
)

ef_data$serious <- factor(
  ifelse(ef_data$serious == 1, "Serious", "NonSerious"),
  levels = c("Serious", "NonSerious")
)

ef_data$pediatric_approval_status <- as.factor(
  ef_data$pediatric_approval_status
)

engineered_features <- individual_metadata$engineered_features

stopifnot(
  all(baseline_features %in% names(ef_data)),
  all(engineered_features %in% names(ef_data)),
  !anyNA(ef_data$report_year),
  identical(
    baseline_features,
    individual_metadata$baseline_features
  ),
  identical(
    baseline_features,
    baseline_metadata$comparison_sets$RF_top_10
  )
)

print(dim(ef_data))
print(table(ef_data$serious))
print(summary(ef_data[, engineered_features]))

# ============================================================
# 4. DATA PARTITION AND CV FOLDS
# ============================================================

train_ids <- as.character(individual_metadata$train_ids)
test_ids <- as.character(individual_metadata$test_ids)

fold_indices <- individual_metadata$fold_indices

stopifnot(
  identical(
    train_ids,
    as.character(baseline_metadata$train_ids)
  ),
  identical(
    test_ids,
    as.character(baseline_metadata$test_ids)
  ),
  identical(
    fold_indices,
    baseline_metadata$fold_indices
  ),
  setequal(
    train_ids,
    as.character(
      partition$primaryid[partition$partition == "train"]
    )
  ),
  setequal(
    test_ids,
    as.character(
      partition$primaryid[partition$partition == "test"]
    )
  ),
  length(intersect(train_ids, test_ids)) == 0,
  setequal(c(train_ids, test_ids), ef_data$primaryid)
)

train_ef <- ef_data[
  match(train_ids, ef_data$primaryid),
  , drop = FALSE
]

test_ef <- ef_data[
  match(test_ids, ef_data$primaryid),
  , drop = FALSE
]

stopifnot(
  identical(train_ef$primaryid, train_ids),
  identical(test_ef$primaryid, test_ids),
  length(fold_indices) == 10
)

print(dim(train_ef))
print(dim(test_ef))

print(table(train_ef$serious))
print(table(test_ef$serious))

print(lengths(fold_indices))

# ============================================================
# 5. PREVIOUS PREDICTIONS VALIDATION
# ============================================================

model_names <- individual_metadata$models

classification_threshold <- individual_metadata$threshold

stopifnot(
  individual_metadata$seed == 2026,
  classification_threshold == 0.5,
  identical(names(individual_predictions), model_names)
)

for (model_name in model_names) {
  
  for (nm in names(individual_predictions[[model_name]])) {
    
    pred <- individual_predictions[[model_name]][[nm]]
    
    stopifnot(
      nrow(pred) == 2 * nrow(train_ef),
      all(table(pred$rowIndex) == 2),
      all(pred$obs == train_ef$serious[pred$rowIndex]),
      setequal(pred$Resample, names(fold_indices))
    )
    
    for (fold_name in names(fold_indices)) {
      
      expected <- setdiff(
        seq_len(nrow(train_ef)),
        fold_indices[[fold_name]]
      )
      
      observed <- pred$rowIndex[
        pred$Resample == fold_name
      ]
      
      stopifnot(
        identical(
          sort(as.integer(observed)),
          sort(as.integer(expected))
        )
      )
    }
  }
  
  cat(model_name, ": previous CV predictions validated\n")
}

# ============================================================
# 6. CUMULATIVE FEATURE SETS
# ============================================================

# Feature order reflects individual CV performance,
# prioritizing overall and minority-class improvements.

ef_order <- c(
  "years_since_init_marketing_auth",
  "years_since_pediatric_approval",
  "pediatric_approval_status",
  "age_from_approved_age",
  "therapy_type"
)

stopifnot(
  setequal(ef_order, engineered_features),
  !anyDuplicated(ef_order)
)

cumulative_sets <- c(
  list(Baseline = baseline_features),
  setNames(
    lapply(seq_along(ef_order), function(k) {
      
      c(
        baseline_features,
        ef_order[seq_len(k)]
      )
    }),
    paste0("Baseline_plus_", seq_along(ef_order), "_EF")
  )
)

stopifnot(
  all(lengths(cumulative_sets) == 10:15),
  all(unlist(cumulative_sets) %in% names(train_ef)),
  identical(
    cumulative_sets[["Baseline_plus_1_EF"]],
    individual_metadata$feature_sets[[
      "Baseline_years_since_init_marketing_auth"
    ]]
  )
)

print(cumulative_sets)

print(
  data.frame(
    feature_set = names(cumulative_sets),
    added_feature = c("None", ef_order),
    n_features = lengths(cumulative_sets)
  ),
  row.names = FALSE
)

# ============================================================
# 7. CROSS-VALIDATION SETTINGS AND HYPERPARAMETER GRIDS
# ============================================================

cv_control <- caret::trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 2,
  index = fold_indices,
  classProbs = TRUE,
  summaryFunction = caret::twoClassSummary,
  savePredictions = "final"
)

ridge_grid <- individual_metadata$ridge_grid
xgb_grid <- individual_metadata$xgb_grid

make_rf_grid <- function(features) {
  expand.grid(mtry = seq_len(length(features)))
}

new_sets <- cumulative_sets[3:6]

print(
  data.frame(
    feature_set = names(new_sets),
    n_features = lengths(new_sets),
    Ridge = nrow(ridge_grid),
    Random_Forest = sapply(
      new_sets,
      function(x) nrow(make_rf_grid(x))
    ),
    XGBoost = nrow(xgb_grid)
  ),
  row.names = FALSE
)

# ============================================================
# 8. PREPROCESSING
# ============================================================

make_ef_recipe <- function(model_data, model_name) {
  
  rec <- recipes::recipe(
    serious ~ .,
    data = model_data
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

# ============================================================
# 9. RIDGE AND RANDOM FOREST MODELING
# ============================================================

fit_ef_model <- function(features, model_name) {
  
  model_data <- train_ef[, c("serious", features)]
  
  model_recipe <- make_ef_recipe(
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
      trControl = cv_control,
      tuneGrid = ridge_grid,
      standardize = TRUE
    )
    
  } else {
    
    fit <- caret::train(
      model_recipe,
      data = model_data,
      method = "rf",
      metric = "ROC",
      trControl = cv_control,
      tuneGrid = make_rf_grid(features),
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

# ============================================================
# 10. NATIVE XGBOOST MODELING
# ============================================================

fit_ef_xgb <- function(features) {
  
  model_data <- train_ef[, c("serious", features)]
  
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
      make_ef_recipe(fold_train, "XGBoost"),
      training = fold_train,
      retain = TRUE
    )
    
    baked_train <- recipes::bake(
      rec,
      new_data = fold_train
    )
    
    baked_valid <- recipes::bake(
      rec,
      new_data = fold_valid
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
            prob >= classification_threshold,
            "Serious",
            "NonSerious"
          ),
          levels = c("Serious", "NonSerious")
        )
      )
    }
    
    cat("CV fold", j, "/", length(fold_indices), "\n")
  }
  
  tuning_results <- cbind(
    xgb_grid,
    ROC = colMeans(cv_scores)
  )
  
  best <- which.max(tuning_results$ROC)
  
  all_predictions <- do.call(
    rbind,
    predictions
  )
  
  list(
    bestTune = xgb_grid[best, , drop = FALSE],
    pred = all_predictions[
      all_predictions$grid_id == best,
      , drop = FALSE
    ],
    tuning_results = tuning_results
  )
}

# ============================================================
# 11. CUMULATIVE EF MODEL TRAINING
# ============================================================

checkpoint_file <- "analysis_data/cumulative_ef_intermediate.rds"

if (file.exists(checkpoint_file)) {
  
  cumulative_models <- readRDS(checkpoint_file)
  
} else {
  
  cumulative_models <- setNames(
    vector("list", length(model_names)),
    model_names
  )
}

for (nm in names(new_sets)) {
  
  for (model_name in model_names) {
    
    if (!is.null(cumulative_models[[model_name]][[nm]])) {
      
      cat("Already completed:", nm, "-", model_name, "\n")
      next
    }
    
    cat("\nTraining:", nm, "-", model_name, "\n")
    
    if (model_name == "XGBoost") {
      
      result <- fit_ef_xgb(new_sets[[nm]])
      
    } else {
      
      result <- fit_ef_model(
        new_sets[[nm]],
        model_name
      )
    }
    
    stopifnot(
      nrow(result$pred) == 2 * nrow(train_ef),
      all(table(result$pred$rowIndex) == 2),
      all(
        result$pred$obs ==
          train_ef$serious[result$pred$rowIndex]
      ),
      setequal(
        result$pred$Resample,
        names(fold_indices)
      )
    )
    
    cumulative_models[[model_name]][[nm]] <- result
    
    saveRDS(
      cumulative_models,
      checkpoint_file
    )
    
    print(result$bestTune)
    
    cat("Completed:", nm, "-", model_name, "\n")
  }
}

# ============================================================
# 12. COMBINED CV PREDICTIONS
# ============================================================

# Baseline and the first cumulative feature set reuse
# previously validated individual EF predictions.

cumulative_predictions <- setNames(
  lapply(model_names, function(model_name) {
    
    c(
      list(
        Baseline =
          individual_predictions[[model_name]][["Baseline"]],
        
        Baseline_plus_1_EF =
          individual_predictions[[model_name]][[
            "Baseline_years_since_init_marketing_auth"
          ]]
      ),
      
      lapply(
        cumulative_models[[model_name]][names(new_sets)],
        function(x) x$pred
      )
    )
  }),
  model_names
)

for (model_name in model_names) {
  
  stopifnot(
    identical(
      names(cumulative_predictions[[model_name]]),
      names(cumulative_sets)
    )
  )
}

print(lapply(cumulative_predictions, names))

print(
  lapply(
    cumulative_predictions,
    function(x) sapply(x, nrow)
  )
)

saveRDS(
  cumulative_predictions,
  "analysis_data/cumulative_ef_cv_predictions.rds"
)

# ============================================================
# 13. PERFORMANCE METRICS
# ============================================================

average_precision <- function(obs, prob) {
  
  positive <- as.integer(obs == "NonSerious")
  
  ord <- order(prob, decreasing = TRUE)
  
  positive <- positive[ord]
  prob <- prob[ord]
  
  endpoints <- c(
    which(diff(prob) != 0),
    length(prob)
  )
  
  tp <- cumsum(positive)[endpoints]
  
  precision <- tp / endpoints
  recall <- tp / sum(positive)
  
  sum(diff(c(0, recall)) * precision)
}

calculate_metrics <- function(pred) {
  
  obs <- pred$obs
  
  predicted <- ifelse(
    pred$Serious >= classification_threshold,
    "Serious",
    "NonSerious"
  )
  
  tp <- sum(obs == "Serious" & predicted == "Serious")
  tn <- sum(obs == "NonSerious" & predicted == "NonSerious")
  fp <- sum(obs == "NonSerious" & predicted == "Serious")
  fn <- sum(obs == "Serious" & predicted == "NonSerious")
  
  sensitivity <- tp / (tp + fn)
  specificity <- tn / (tn + fp)
  
  precision_ns <- ifelse(
    tn + fn == 0,
    0,
    tn / (tn + fn)
  )
  
  f1_ns <- ifelse(
    precision_ns + specificity == 0,
    0,
    2 * precision_ns * specificity /
      (precision_ns + specificity)
  )
  
  c(
    ROC_AUC = as.numeric(
      pROC::auc(
        pROC::roc(
          obs,
          pred$Serious,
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
    Precision_NonSerious = precision_ns,
    F1_NonSerious = f1_ns,
    AP_NonSerious = average_precision(
      obs,
      pred$NonSerious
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

cumulative_fold_metrics <- data.table::rbindlist(
  lapply(model_names, function(model_name) {
    
    data.table::rbindlist(
      lapply(names(cumulative_sets), function(nm) {
        
        pred <- cumulative_predictions[[model_name]][[nm]]
        
        data.table::rbindlist(
          lapply(names(fold_indices), function(fold_name) {
            
            fold_pred <- pred[
              pred$Resample == fold_name,
            ]
            
            expected <- setdiff(
              seq_len(nrow(train_ef)),
              fold_indices[[fold_name]]
            )
            
            stopifnot(
              identical(
                sort(as.integer(fold_pred$rowIndex)),
                sort(as.integer(expected))
              )
            )
            
            data.frame(
              model = model_name,
              feature_set = nm,
              n_features = length(cumulative_sets[[nm]]),
              Resample = fold_name,
              as.list(calculate_metrics(fold_pred))
            )
          })
        )
      })
    )
  })
)

stopifnot(
  nrow(cumulative_fold_metrics) == 180,
  !anyNA(cumulative_fold_metrics)
)

print(dim(cumulative_fold_metrics))
print(head(cumulative_fold_metrics))

# ============================================================
# 14. PERFORMANCE COMPARISON
# ============================================================

cumulative_comparison <- cumulative_fold_metrics[
  ,
  c(
    lapply(.SD, mean),
    list(ROC_SD = sd(ROC_AUC))
  ),
  by = .(model, feature_set, n_features),
  .SDcols = metric_names
]

cumulative_comparison <- cumulative_comparison[
  order(model, n_features)
]

# Previously evaluated feature sets retain identical CV metrics.

for (model_name in model_names) {
  
  for (nm in c("Baseline", "Baseline_plus_1_EF")) {
    
    previous_name <- if (nm == "Baseline") {
      "Baseline"
    } else {
      "Baseline_years_since_init_marketing_auth"
    }
    
    current <- cumulative_comparison[
      cumulative_comparison$model == model_name &
        cumulative_comparison$feature_set == nm,
      ..metric_names
    ]
    
    previous <- individual_comparison[
      individual_comparison$model == model_name &
        individual_comparison$feature_set == previous_name,
      metric_names,
      drop = FALSE
    ]
    
    stopifnot(
      isTRUE(
        all.equal(
          as.numeric(as.matrix(current)),
          as.numeric(as.matrix(previous)),
          tolerance = 1e-10
        )
      )
    )
  }
}

cat("Previous CV metrics successfully reproduced\n")

cumulative_overall <- cumulative_comparison[
  ,
  lapply(.SD, mean),
  by = .(feature_set, n_features),
  .SDcols = metric_names
]

cumulative_overall <- cumulative_overall[
  order(n_features)
]

print(
  as.data.frame(cumulative_comparison),
  digits = 5,
  row.names = FALSE
)

print(
  as.data.frame(cumulative_overall),
  digits = 5,
  row.names = FALSE
)

# ============================================================
# 15. PERFORMANCE CHANGES
# ============================================================

cumulative_delta <- data.table::copy(
  cumulative_comparison
)

cumulative_delta[
  ,
  (metric_names) := lapply(
    .SD,
    function(x) x - x[1]
  ),
  by = model,
  .SDcols = metric_names
]

cumulative_step_delta <- data.table::copy(
  cumulative_comparison
)

cumulative_step_delta[
  ,
  (metric_names) := lapply(
    .SD,
    function(x) c(0, diff(x))
  ),
  by = model,
  .SDcols = metric_names
]

cumulative_delta[, ROC_SD := NULL]
cumulative_step_delta[, ROC_SD := NULL]

cumulative_overall_delta <- cumulative_delta[
  ,
  lapply(.SD, mean),
  by = .(feature_set, n_features),
  .SDcols = metric_names
][order(n_features)]

cumulative_overall_step_delta <- cumulative_step_delta[
  ,
  lapply(.SD, mean),
  by = .(feature_set, n_features),
  .SDcols = metric_names
][order(n_features)]

print(
  as.data.frame(cumulative_delta),
  digits = 5,
  row.names = FALSE
)

print(
  as.data.frame(cumulative_overall_delta),
  digits = 5,
  row.names = FALSE
)

print(
  as.data.frame(cumulative_overall_step_delta),
  digits = 5,
  row.names = FALSE
)

# Mean ROC-AUC increases across all cumulative feature sets,
# with the largest improvement after adding the first EF.
# Baseline + 1 EF achieves the highest mean specificity,
# balanced accuracy and minority-class F1.
# Baseline + 2 EF achieves the highest mean average precision.
# All cumulative EF sets improve all eight Random Forest metrics.
# No cumulative EF set improves Ridge ROC-AUC.
# Adding age_from_approved_age reduces six of eight mean metrics
# relative to the preceding feature set.
# Performance improvements are descriptive CV comparisons.

# ============================================================
# 16. VISUALIZATIONS
# ============================================================

# 16.1. Cumulative performance by model

metric_labels <- c(
  ROC_AUC = "ROC-AUC",
  Accuracy = "Accuracy",
  Sensitivity = "Sensitivity",
  Specificity = "Specificity",
  Balanced_Accuracy = "Balanced Accuracy",
  Precision_NonSerious = "Precision (NonSerious)",
  F1_NonSerious = "F1 (NonSerious)",
  AP_NonSerious = "AP (NonSerious)"
)

set_labels <- c(
  "Baseline",
  "+1 EF",
  "+2 EF",
  "+3 EF",
  "+4 EF",
  "+5 EF"
)

performance_long <- data.table::melt(
  cumulative_comparison,
  id.vars = c("model", "feature_set", "n_features"),
  measure.vars = metric_names,
  variable.name = "metric",
  value.name = "value"
)

performance_long$metric <- factor(
  performance_long$metric,
  levels = metric_names,
  labels = unname(metric_labels)
)

p_cumulative_performance <- ggplot(
  performance_long,
  aes(
    x = n_features,
    y = value,
    color = model,
    group = model
  )
) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 2.2) +
  facet_wrap(
    ~ metric,
    scales = "free_y",
    ncol = 2
  ) +
  scale_x_continuous(
    breaks = 10:15,
    labels = set_labels
  ) +
  labs(
    title = "Cumulative engineered feature performance",
    x = "Feature set",
    y = "Mean CV performance",
    color = "Model"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "bottom",
    strip.text = element_text(face = "bold"),
    axis.text.x = element_text(angle = 30, hjust = 1),
    panel.grid.minor = element_blank()
  )

print(p_cumulative_performance)

# 16.2. Overall improvement relative to baseline

overall_delta_long <- data.table::melt(
  cumulative_overall_delta[n_features > 10],
  id.vars = c("feature_set", "n_features"),
  measure.vars = metric_names,
  variable.name = "metric",
  value.name = "delta"
)

overall_delta_long$metric <- factor(
  overall_delta_long$metric,
  levels = metric_names,
  labels = unname(metric_labels)
)

overall_delta_long$delta_pp <-
  overall_delta_long$delta * 100

p_cumulative_delta <- ggplot(
  overall_delta_long,
  aes(
    x = factor(n_features),
    y = delta_pp,
    fill = delta_pp >= 0
  )
) +
  geom_col(width = 0.7) +
  geom_hline(yintercept = 0, color = "grey40") +
  facet_wrap(
    ~ metric,
    scales = "free_y",
    ncol = 2
  ) +
  scale_x_discrete(labels = set_labels[-1]) +
  scale_fill_manual(
    values = c("FALSE" = "#C44E52", "TRUE" = "#55A868"),
    guide = "none"
  ) +
  labs(
    title = "Cumulative performance improvement over baseline",
    subtitle = "Mean change across three models",
    x = "Feature set",
    y = "Change (percentage points)"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    strip.text = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

print(p_cumulative_delta)

# 16.3. Marginal contribution of each added EF

step_delta_long <- data.table::melt(
  cumulative_overall_step_delta[n_features > 10],
  id.vars = c("feature_set", "n_features"),
  measure.vars = metric_names,
  variable.name = "metric",
  value.name = "delta"
)

step_delta_long$metric <- factor(
  step_delta_long$metric,
  levels = metric_names,
  labels = unname(metric_labels)
)

step_delta_long$delta_pp <-
  step_delta_long$delta * 100

ef_labels <- c(
  "Initial authorization years",
  "Pediatric approval years",
  "Pediatric approval status",
  "Age from approved age",
  "Therapy type"
)

step_delta_long$added_feature <- factor(
  step_delta_long$n_features,
  levels = 11:15,
  labels = ef_labels
)

p_cumulative_step_delta <- ggplot(
  step_delta_long,
  aes(
    x = added_feature,
    y = metric,
    fill = delta_pp
  )
) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(
    aes(label = sprintf("%+.2f", delta_pp)),
    size = 3.5
  ) +
  scale_fill_gradient2(
    low = "#C44E52",
    mid = "white",
    high = "#55A868",
    midpoint = 0
  ) +
  labs(
    title = "Marginal contribution of engineered features",
    subtitle = "Mean change relative to the preceding feature set",
    x = "Newly added feature",
    y = NULL,
    fill = "Change (pp)"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.x = element_text(angle = 30, hjust = 1),
    panel.grid = element_blank(),
    legend.position = "bottom"
  )

print(p_cumulative_step_delta)

# ============================================================
# 17. RESULTS EXPORT
# ============================================================

output_dir <- "analysis_data/classification_cumulative_EF"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# 17.1. Performance tables

tables <- list(
  cumulative_ef_comparison = cumulative_comparison,
  cumulative_ef_fold_metrics = cumulative_fold_metrics,
  cumulative_ef_overall = cumulative_overall,
  cumulative_ef_delta = cumulative_delta,
  cumulative_ef_step_delta = cumulative_step_delta,
  cumulative_ef_overall_delta = cumulative_overall_delta,
  cumulative_ef_overall_step_delta = cumulative_overall_step_delta
)

for (nm in names(tables)) {
  
  write.csv(
    tables[[nm]],
    file.path(output_dir, paste0(nm, ".csv")),
    row.names = FALSE
  )
}

# 17.2. Best hyperparameters

cumulative_best_tuning <- data.table::rbindlist(
  lapply(model_names, function(model_name) {
    
    data.table::rbindlist(
      lapply(names(cumulative_sets)[-1], function(nm) {
        
        best_tune <- if (nm == "Baseline_plus_1_EF") {
          
          individual_models[[model_name]][[
            "Baseline_years_since_init_marketing_auth"
          ]]$bestTune
          
        } else {
          
          cumulative_models[[model_name]][[nm]]$bestTune
        }
        
        data.frame(
          model = model_name,
          feature_set = nm,
          best_tune
        )
      }),
      fill = TRUE
    )
  }),
  fill = TRUE
)

write.csv(
  cumulative_best_tuning,
  file.path(output_dir, "cumulative_ef_best_tuning.csv"),
  row.names = FALSE
)

# 17.3. Feature set membership

cumulative_membership <- data.table::rbindlist(
  lapply(names(cumulative_sets), function(nm) {
    
    data.frame(
      feature_set = nm,
      feature = cumulative_sets[[nm]],
      feature_type = ifelse(
        cumulative_sets[[nm]] %in% baseline_features,
        "Baseline",
        "Engineered"
      )
    )
  })
)

write.csv(
  cumulative_membership,
  file.path(output_dir, "cumulative_ef_feature_sets.csv"),
  row.names = FALSE
)

# 17.4. Model results and reproducibility metadata

cumulative_metadata <- list(
  baseline_features = baseline_features,
  engineered_features = engineered_features,
  ef_order = ef_order,
  feature_sets = cumulative_sets,
  models = model_names,
  fold_indices = fold_indices,
  train_ids = train_ids,
  test_ids = test_ids,
  seed = 2026,
  threshold = classification_threshold,
  ridge_grid = ridge_grid,
  rf_grids = lapply(cumulative_sets, make_rf_grid),
  xgb_grid = xgb_grid
)

saveRDS(
  cumulative_metadata,
  file.path(output_dir, "cumulative_ef_metadata.rds")
)

saveRDS(
  cumulative_models,
  file.path(output_dir, "cumulative_ef_model_results.rds")
)

saveRDS(
  cumulative_predictions,
  file.path(output_dir, "cumulative_ef_cv_predictions.rds")
)

writeLines(
  capture.output(sessionInfo()),
  file.path(output_dir, "r_session_info.txt")
)

# 17.5. Figures

ggsave(
  file.path(output_dir, "cumulative_ef_performance.png"),
  plot = p_cumulative_performance,
  width = 13,
  height = 10,
  dpi = 300,
  bg = "white"
)

ggsave(
  file.path(output_dir, "cumulative_ef_delta.png"),
  plot = p_cumulative_delta,
  width = 13,
  height = 10,
  dpi = 300,
  bg = "white"
)

ggsave(
  file.path(output_dir, "cumulative_ef_step_delta.png"),
  plot = p_cumulative_step_delta,
  width = 13,
  height = 8,
  dpi = 300,
  bg = "white"
)

# 17.6. Export validation

exported_files <- list.files(
  output_dir,
  full.names = TRUE
)

print(
  data.frame(
    file = basename(exported_files),
    size_bytes = file.info(exported_files)$size
  ),
  row.names = FALSE
)

stopifnot(
  length(exported_files) == 16,
  all(file.info(exported_files)$size > 0)
)