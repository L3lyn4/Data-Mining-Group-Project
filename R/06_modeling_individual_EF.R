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
# 2. DATA LOADING
# ============================================================

ef_data <- as.data.frame(
  readRDS("analysis_data/analysis_data_engineered.rds")
)

ef_data$malignancy_group <- NULL

baseline_features <- readRDS(
  "analysis_data/baseline_features.rds"
)

partition <- readRDS(
  "analysis_data/data_partition.rds"
)

baseline_metadata <- readRDS(
  "analysis_data/baseline_comparison_metadata.rds"
)

baseline_results <- readRDS(
  "analysis_data/baseline_final_comparison.rds"
)

baseline_predictions <- readRDS(
  "analysis_data/baseline_cv_predictions.rds"
)

print(dim(ef_data))
print(names(ef_data))
print(baseline_features)
print(head(partition))
print(names(baseline_metadata))

# ============================================================
# 3. DATA PREPARATION
# ============================================================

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

engineered_features <- c(
  "therapy_type",
  "pediatric_approval_status",
  "age_from_approved_age",
  "years_since_init_marketing_auth",
  "years_since_pediatric_approval"
)

ef_data$pediatric_approval_status <- as.factor(
  ef_data$pediatric_approval_status
)

stopifnot(
  all(baseline_features %in% names(ef_data)),
  all(engineered_features %in% names(ef_data)),
  !anyNA(ef_data$report_year),
  identical(
    baseline_features,
    baseline_metadata$comparison_sets$RF_top_10
  )
)

print(summary(ef_data[, engineered_features]))

print(sapply(
  ef_data[, engineered_features],
  function(x) mean(is.na(x)) * 100
))

# ============================================================
# 4. DATA PARTITION AND CV FOLDS
# ============================================================

# Original partition, observation order and CV folds
# are retained for direct performance comparison.

train_ids <- as.character(baseline_metadata$train_ids)
test_ids <- as.character(baseline_metadata$test_ids)

stopifnot(
  setequal(
    train_ids,
    as.character(partition$primaryid[partition$partition == "train"])
  ),
  setequal(
    test_ids,
    as.character(partition$primaryid[partition$partition == "test"])
  ),
  length(intersect(train_ids, test_ids)) == 0,
  setequal(c(train_ids, test_ids), ef_data$primaryid)
)

train_ef <- ef_data[
  match(train_ids, ef_data$primaryid),
  ,
  drop = FALSE
]

test_ef <- ef_data[
  match(test_ids, ef_data$primaryid),
  ,
  drop = FALSE
]

fold_indices <- baseline_metadata$fold_indices

stopifnot(
  identical(train_ef$primaryid, train_ids),
  identical(test_ef$primaryid, test_ids),
  length(fold_indices) == 10
)

print(dim(train_ef))
print(dim(test_ef))

print(table(train_ef$serious))
print(table(test_ef$serious))

print(sapply(fold_indices, length))

# ============================================================
# 5. BASELINE CONSISTENCY VALIDATION
# ============================================================

clean_reference <- as.data.frame(
  readRDS("analysis_data/analysis_data_clean.rds")
)

clean_reference$primaryid <- as.character(
  clean_reference$primaryid
)

clean_reference$report_date <- as.Date(
  as.character(clean_reference$fda_dt),
  format = "%Y%m%d"
)

clean_reference$report_year <- as.integer(
  format(clean_reference$report_date, "%Y")
)

clean_reference$serious <- factor(
  ifelse(clean_reference$serious == 1, "Serious", "NonSerious"),
  levels = c("Serious", "NonSerious")
)

train_reference <- clean_reference[
  match(train_ids, clean_reference$primaryid),
  ,
  drop = FALSE
]

validation_features <- c(
  "primaryid",
  "serious",
  baseline_features
)

baseline_consistency <- sapply(
  validation_features,
  function(v) {
    identical(
      train_reference[[v]],
      train_ef[[v]]
    )
  }
)

print(baseline_consistency)

stopifnot(all(baseline_consistency))

# ============================================================
# 6. BASELINE CV PREDICTIONS VALIDATION
# ============================================================

print(names(baseline_predictions))
print(class(baseline_results))
print(names(baseline_results))

print(
  baseline_results[
    baseline_results$feature_set == "RF_top_10",
  ]
)

str(baseline_predictions, max.level = 2)

# ============================================================
# 7. FEATURE SETS
# ============================================================

# Each feature set extends the fixed baseline by one EF.

ef_sets <- setNames(
  lapply(
    engineered_features,
    function(ef) c(baseline_features, ef)
  ),
  paste0("Baseline_", engineered_features)
)

stopifnot(
  length(ef_sets) == 5,
  all(lengths(ef_sets) == 11),
  all(unlist(ef_sets) %in% names(train_ef))
)

print(ef_sets)

print(data.frame(
  feature_set = names(ef_sets),
  n_features = lengths(ef_sets)
))

# ============================================================
# 8. CROSS-VALIDATION SETTINGS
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

model_names <- c("Ridge", "Random_Forest", "XGBoost")

classification_threshold <- baseline_metadata$threshold

stopifnot(
  baseline_metadata$seed == 2026,
  classification_threshold == 0.5
)

# Baseline out-of-fold predictions match the original CV partition.

for (model_name in model_names) {
  
  pred <- baseline_predictions[[model_name]][["RF_top_10"]]
  
  stopifnot(
    nrow(pred) == 2 * nrow(train_ef),
    all(table(pred$rowIndex) == 2),
    all(pred$obs == train_ef$serious[pred$rowIndex]),
    setequal(unique(pred$Resample), names(fold_indices))
  )
  
  for (fold_name in names(fold_indices)) {
    
    validation_indices <- setdiff(
      seq_len(nrow(train_ef)),
      fold_indices[[fold_name]]
    )
    
    stopifnot(
      setequal(
        pred$rowIndex[pred$Resample == fold_name],
        validation_indices
      )
    )
  }
  
  cat(model_name, ": CV predictions validated\n")
}

# ============================================================
# 9. PREPROCESSING
# ============================================================

# Preprocessing is estimated within each training fold,
# using the same pipeline as the baseline models.

make_ef_recipe <- function(model_data, model_name) {
  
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

# ============================================================
# 10. HYPERPARAMETER GRIDS
# ============================================================

ridge_grid <- expand.grid(
  alpha = 0,
  lambda = 10^seq(-5, 1, length.out = 100)
)

rf_grid <- expand.grid(
  mtry = seq_len(11)
)

xgb_grid <- expand.grid(
  nrounds = c(100, 200, 300),
  max_depth = c(2, 4, 6)
)

print(data.frame(
  model = model_names,
  n_combinations = c(
    nrow(ridge_grid),
    nrow(rf_grid),
    nrow(xgb_grid)
  )
))

# ============================================================
# 11. RIDGE AND RANDOM FOREST MODELING
# ============================================================

# Hyperparameters are selected by mean CV ROC-AUC.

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

# ============================================================
# 12. NATIVE XGBOOST MODELING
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


# ============================================================
# 14. PERFORMANCE METRICS
# ============================================================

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
      d$Serious >= classification_threshold,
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

# Baseline and individual EF predictions use identical CV folds.

all_cv_predictions <- lapply(
  model_names,
  function(model_name) {
    
    c(
      list(
        Baseline = baseline_predictions[[model_name]][["RF_top_10"]]
      ),
      ef_cv_predictions[[model_name]]
    )
  }
)

names(all_cv_predictions) <- model_names

all_feature_sets <- c(
  list(Baseline = baseline_features),
  ef_sets
)

for (models in all_cv_predictions) {
  
  for (predictions in models) {
    
    stopifnot(
      setequal(predictions$Resample, names(fold_indices))
    )
    
    for (fold_name in names(fold_indices)) {
      
      expected <- setdiff(
        seq_len(nrow(train_ef)),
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

# Metrics are calculated separately for each validation fold.

ef_fold_metrics <- do.call(
  rbind,
  lapply(model_names, function(model_name) {
    
    do.call(
      rbind,
      lapply(names(all_feature_sets), function(nm) {
        
        predictions <- all_cv_predictions[[model_name]][[nm]]
        
        do.call(
          rbind,
          lapply(
            split(predictions, predictions$Resample),
            function(d) {
              
              data.frame(
                model = model_name,
                feature_set = nm,
                n_features = length(all_feature_sets[[nm]]),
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

rownames(ef_fold_metrics) <- NULL

stopifnot(
  nrow(ef_fold_metrics) == 180,
  all(is.finite(as.matrix(ef_fold_metrics[, metric_names])))
)

print(dim(ef_fold_metrics))
print(head(ef_fold_metrics))
print(table(
  ef_fold_metrics$model,
  ef_fold_metrics$feature_set
))

# ============================================================
# 15. INDIVIDUAL EF COMPARISON
# ============================================================

# 15.1. Mean cross-validated performance

ef_comparison <- aggregate(
  ef_fold_metrics[, metric_names],
  by = ef_fold_metrics[, c(
    "model",
    "feature_set",
    "n_features"
  )],
  FUN = mean
)

ef_roc_sd <- aggregate(
  ROC_AUC ~ model + feature_set,
  data = ef_fold_metrics,
  FUN = sd
)

names(ef_roc_sd)[3] <- "ROC_SD"

ef_comparison <- merge(
  ef_comparison,
  ef_roc_sd,
  by = c("model", "feature_set")
)

ef_comparison <- ef_comparison[, c(
  "model",
  "feature_set",
  "n_features",
  "ROC_AUC",
  "ROC_SD",
  setdiff(metric_names, "ROC_AUC")
)]

ef_comparison <- ef_comparison[
  order(
    ef_comparison$model,
    -ef_comparison$ROC_AUC
  ),
]

rownames(ef_comparison) <- NULL

print(ef_comparison, row.names = FALSE, digits = 5)


# 15.2. Baseline performance validation

baseline_reference <- baseline_results[
  baseline_results$feature_set == "RF_top_10",
]

baseline_recalculated <- ef_comparison[
  ef_comparison$feature_set == "Baseline",
]

baseline_reference <- baseline_reference[
  match(baseline_recalculated$model, baseline_reference$model),
]

validation_metrics <- c(metric_names, "ROC_SD")

baseline_metric_check <- all.equal(
  as.matrix(baseline_reference[, validation_metrics]),
  as.matrix(baseline_recalculated[, validation_metrics]),
  check.attributes = FALSE,
  tolerance = 1e-10
)

print(baseline_metric_check)

stopifnot(isTRUE(baseline_metric_check))


# 15.3. Performance change relative to baseline

ef_delta <- ef_comparison[
  ef_comparison$feature_set != "Baseline",
  c("model", "feature_set", "n_features", metric_names)
]

for (metric in metric_names) {
  
  ef_delta[[metric]] <- ef_delta[[metric]] -
    baseline_recalculated[[metric]][
      match(ef_delta$model, baseline_recalculated$model)
    ]
}

rownames(ef_delta) <- NULL

print(ef_delta, row.names = FALSE, digits = 5)


# 15.4. Mean performance across algorithms

ef_overall <- aggregate(
  ef_comparison[, metric_names],
  by = ef_comparison[, c(
    "feature_set",
    "n_features"
  )],
  FUN = mean
)

ef_overall <- ef_overall[
  order(-ef_overall$ROC_AUC),
]

rownames(ef_overall) <- NULL

print(ef_overall, row.names = FALSE, digits = 5)


# 15.5. Mean incremental performance across algorithms

ef_overall_delta <- aggregate(
  ef_delta[, metric_names],
  by = ef_delta[, c("feature_set", "n_features")],
  FUN = mean
)

ef_overall_delta <- ef_overall_delta[
  order(-ef_overall_delta$ROC_AUC),
]

rownames(ef_overall_delta) <- NULL

print(ef_overall_delta, row.names = FALSE, digits = 5)

# Recalculated baseline metrics matched the original results.

# Years since initial marketing authorization improved all
# eight mean performance metrics across algorithms.
# Years since pediatric approval improved seven of eight.

# Both authorization-related features improved ROC-AUC
# and minority-class performance in RF and XGBoost.
# No individual EF improved Ridge ROC-AUC.

# The remaining EFs showed limited or mixed incremental value.
# Observed CV improvements are descriptive.

# ============================================================
# 16. PERFORMANCE VISUALIZATION
# ============================================================

feature_labels <- c(
  Baseline = "Baseline",
  Baseline_therapy_type = "Therapy type",
  Baseline_pediatric_approval_status = "Pediatric approval status",
  Baseline_age_from_approved_age = "Age from approved age",
  Baseline_years_since_init_marketing_auth = "Years since initial authorization",
  Baseline_years_since_pediatric_approval = "Years since pediatric approval"
)

metric_labels <- c(
  ROC_AUC = "ROC-AUC",
  Accuracy = "Accuracy",
  Sensitivity = "Sensitivity",
  Specificity = "Specificity",
  Balanced_Accuracy = "Balanced accuracy",
  Precision_NonSerious = "Precision (NonSerious)",
  F1_NonSerious = "F1 (NonSerious)",
  AP_NonSerious = "AP (NonSerious)"
)

feature_order <- c(
  "Baseline",
  ef_overall_delta$feature_set
)

plot_theme <- theme_minimal(base_size = 12) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold"),
    strip.text = element_text(face = "bold"),
    legend.position = "bottom"
  )

# 16.2. Overall incremental performance

overall_plot_data <- data.table::melt(
  as.data.table(ef_overall_delta),
  id.vars = c("feature_set", "n_features"),
  measure.vars = metric_names,
  variable.name = "metric",
  value.name = "delta"
)

overall_plot_data$delta_pp <- overall_plot_data$delta * 100

overall_plot_data$feature <- factor(
  feature_labels[overall_plot_data$feature_set],
  levels = rev(unname(feature_labels[feature_order[-1]]))
)

overall_plot_data$metric <- factor(
  overall_plot_data$metric,
  levels = metric_names,
  labels = unname(metric_labels)
)

overall_plot_data$direction <- ifelse(
  overall_plot_data$delta_pp >= 0,
  "Improvement",
  "Decrease"
)

p_ef_overall_delta <- ggplot(
  overall_plot_data,
  aes(x = delta_pp, y = feature, fill = direction)
) +
  geom_col(width = 0.65) +
  geom_vline(
    xintercept = 0,
    colour = "grey40",
    linewidth = 0.4
  ) +
  facet_wrap(~ metric, ncol = 2) +
  scale_fill_manual(
    values = c(
      Improvement = "#32936F",
      Decrease = "#C65D57"
    )
  ) +
  labs(
    title = "Incremental performance of individual engineered features",
    subtitle = "Mean change across Ridge, Random Forest and XGBoost",
    x = "Change from baseline (percentage points)",
    y = NULL,
    fill = NULL
  ) +
  plot_theme

print(p_ef_overall_delta)

# 16.3. Model-specific incremental performance

model_plot_data <- data.table::melt(
  as.data.table(ef_delta),
  id.vars = c("model", "feature_set", "n_features"),
  measure.vars = metric_names,
  variable.name = "metric",
  value.name = "delta"
)

model_plot_data$delta_pp <- model_plot_data$delta * 100

model_plot_data$feature <- factor(
  feature_labels[model_plot_data$feature_set],
  levels = rev(unname(feature_labels[feature_order[-1]]))
)

model_plot_data$metric <- factor(
  model_plot_data$metric,
  levels = metric_names,
  labels = unname(metric_labels)
)

model_plot_data$model <- factor(
  model_plot_data$model,
  levels = model_names,
  labels = c("Ridge", "Random Forest", "XGBoost")
)

p_ef_model_delta <- ggplot(
  model_plot_data,
  aes(x = metric, y = feature, fill = delta_pp)
) +
  geom_tile(colour = "white", linewidth = 0.6) +
  geom_text(
    aes(label = sprintf("%+.2f", delta_pp)),
    size = 3
  ) +
  facet_wrap(~ model, ncol = 1) +
  scale_fill_gradient2(
    low = "#C65D57",
    mid = "white",
    high = "#32936F",
    midpoint = 0
  ) +
  labs(
    title = "Model-specific effects of engineered features",
    subtitle = "Change relative to the corresponding baseline model",
    x = NULL,
    y = NULL,
    fill = "Change (pp)"
  ) +
  plot_theme +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(angle = 35, hjust = 1)
  )

print(p_ef_model_delta)

# 16.4. Absolute cross-validated performance

plot_metrics <- c(
  "ROC_AUC",
  "Balanced_Accuracy",
  "F1_NonSerious",
  "AP_NonSerious"
)

absolute_plot_data <- data.table::melt(
  as.data.table(ef_comparison),
  id.vars = c("model", "feature_set", "n_features"),
  measure.vars = plot_metrics,
  variable.name = "metric",
  value.name = "value"
)

absolute_plot_data$feature <- factor(
  feature_labels[absolute_plot_data$feature_set],
  levels = rev(unname(feature_labels[feature_order]))
)

absolute_plot_data$metric <- factor(
  absolute_plot_data$metric,
  levels = plot_metrics,
  labels = unname(metric_labels[plot_metrics])
)

absolute_plot_data$model <- factor(
  absolute_plot_data$model,
  levels = model_names,
  labels = c("Ridge", "Random Forest", "XGBoost")
)

p_ef_absolute <- ggplot(
  absolute_plot_data,
  aes(x = value, y = feature, colour = model)
) +
  geom_point(
    size = 2.8,
    position = position_dodge(width = 0.5)
  ) +
  facet_wrap(
    ~ metric,
    scales = "free_x",
    ncol = 2
  ) +
  scale_colour_manual(
    values = c(
      Ridge = "#64748B",
      "Random Forest" = "#32936F",
      XGBoost = "#3973AC"
    )
  ) +
  labs(
    title = "Baseline and individual engineered feature performance",
    subtitle = "Mean performance across repeated cross-validation folds",
    x = "Performance",
    y = NULL,
    colour = "Model"
  ) +
  plot_theme

print(p_ef_absolute)

# ============================================================
# 17. RESULTS EXPORT
# ============================================================

output_dir <- "analysis_data/classification_individual_EF"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# 17.1. Performance tables

write.csv(
  ef_comparison,
  file.path(output_dir, "individual_ef_comparison.csv"),
  row.names = FALSE
)

write.csv(
  ef_delta,
  file.path(output_dir, "individual_ef_delta.csv"),
  row.names = FALSE
)

write.csv(
  ef_overall,
  file.path(output_dir, "individual_ef_overall.csv"),
  row.names = FALSE
)

write.csv(
  ef_overall_delta,
  file.path(output_dir, "individual_ef_overall_delta.csv"),
  row.names = FALSE
)

write.csv(
  ef_fold_metrics,
  file.path(output_dir, "individual_ef_fold_metrics.csv"),
  row.names = FALSE
)


# 17.2. Selected hyperparameters

ef_best_tuning <- data.table::rbindlist(
  lapply(model_names, function(model_name) {
    
    data.table::rbindlist(
      lapply(names(ef_sets), function(nm) {
        
        data.frame(
          model = model_name,
          feature_set = nm,
          ef_models[[model_name]][[nm]]$bestTune
        )
      }),
      fill = TRUE
    )
  }),
  fill = TRUE
)

write.csv(
  ef_best_tuning,
  file.path(output_dir, "individual_ef_best_tuning.csv"),
  row.names = FALSE
)

# 17.3. Feature set membership

ef_membership <- do.call(
  rbind,
  lapply(names(all_feature_sets), function(nm) {
    
    data.frame(
      feature_set = nm,
      feature = all_feature_sets[[nm]]
    )
  })
)

write.csv(
  ef_membership,
  file.path(output_dir, "individual_ef_feature_sets.csv"),
  row.names = FALSE
)


# 17.4. Analysis metadata

saveRDS(
  list(
    baseline_features = baseline_features,
    engineered_features = engineered_features,
    feature_sets = all_feature_sets,
    models = model_names,
    fold_indices = fold_indices,
    train_ids = train_ids,
    test_ids = test_ids,
    seed = 2026,
    threshold = classification_threshold,
    ridge_grid = ridge_grid,
    rf_grid = rf_grid,
    xgb_grid = xgb_grid
  ),
  file.path(output_dir, "individual_ef_metadata.rds")
)

saveRDS(
  ef_models,
  file.path(output_dir, "individual_ef_model_results.rds")
)

saveRDS(
  all_cv_predictions,
  file.path(output_dir, "individual_ef_cv_predictions.rds")
)

capture.output(
  sessionInfo(),
  file = file.path(output_dir, "r_session_info.txt")
)


# 17.5. Performance visualizations

ggsave(
  file.path(output_dir, "individual_ef_overall_delta.png"),
  plot = p_ef_overall_delta,
  width = 13,
  height = 10,
  dpi = 300,
  bg = "white"
)

ggsave(
  file.path(output_dir, "individual_ef_model_delta.png"),
  plot = p_ef_model_delta,
  width = 13,
  height = 9,
  dpi = 300,
  bg = "white"
)

ggsave(
  file.path(output_dir, "individual_ef_absolute.png"),
  plot = p_ef_absolute,
  width = 13,
  height = 8,
  dpi = 300,
  bg = "white"
)


# 17.6. Export validation

print(list.files(output_dir))

print(
  file.info(
    list.files(output_dir, full.names = TRUE)
  )[, "size", drop = FALSE]
)