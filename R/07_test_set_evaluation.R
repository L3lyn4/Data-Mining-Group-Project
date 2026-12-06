# ============================================================
# FINAL TEST SET EVALUATION
# ============================================================

# Objective:
# Evaluate the three agreed scenarios on the held-out test set:
#   1. Baseline (RF_top_10)
#   2. Baseline + years_since_init_marketing_auth
#   3. Baseline + all five engineered features
# for Ridge, Random Forest and XGBoost.

# Feature sets, hyperparameters and the classification threshold
# were fixed by cross-validation on the training set before this
# evaluation. Do not add or change scenarios after viewing results.

# Requires outputs from 04_baseline_feature_selection.R,
# 05_feature_engineering.R, 06_modeling_individual_EF.R and
# 06_modeling_cumulative_EF.R.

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

n_bootstrap <- 2000

output_dir <- "analysis_data/test_set_evaluation"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Persist final fitted models for the separate interpretability script.
model_dir <- file.path(output_dir, "models")
dir.create(model_dir, showWarnings = FALSE, recursive = TRUE)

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

individual_metadata <- readRDS(
  "analysis_data/classification_individual_EF/individual_ef_metadata.rds"
)

cumulative_metadata <- readRDS(
  "analysis_data/classification_cumulative_EF/cumulative_ef_metadata.rds"
)

individual_tuning <- read.csv(
  "analysis_data/classification_individual_EF/individual_ef_best_tuning.csv"
)

cumulative_tuning <- read.csv(
  "analysis_data/classification_cumulative_EF/cumulative_ef_best_tuning.csv"
)

cumulative_cv <- read.csv(
  "analysis_data/classification_cumulative_EF/cumulative_ef_comparison.csv"
)

# ============================================================
# 3. DATA PREPARATION
# ============================================================

# Identical to 06_modeling_individual_EF.R and
# 06_modeling_cumulative_EF.R.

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
  identical(baseline_features, individual_metadata$baseline_features),
  identical(baseline_features, baseline_metadata$comparison_sets$RF_top_10),
  all(engineered_features %in% names(ef_data)),
  !anyNA(ef_data$report_year)
)

# ============================================================
# 4. DATA PARTITION
# ============================================================

train_ids <- as.character(baseline_metadata$train_ids)
test_ids <- as.character(baseline_metadata$test_ids)

stopifnot(
  identical(train_ids, as.character(individual_metadata$train_ids)),
  identical(test_ids, as.character(individual_metadata$test_ids)),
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

train_ef <- ef_data[match(train_ids, ef_data$primaryid), , drop = FALSE]
test_ef <- ef_data[match(test_ids, ef_data$primaryid), , drop = FALSE]

stopifnot(
  identical(train_ef$primaryid, train_ids),
  identical(test_ef$primaryid, test_ids)
)

print(table(train_ef$serious))
print(table(test_ef$serious))

# ============================================================
# 5. SCENARIOS
# ============================================================

# Feature order matches 06_modeling_cumulative_EF.R.

feature_sets <- list(
  Baseline = baseline_features,
  Baseline_plus_init_auth = cumulative_metadata$feature_sets[["Baseline_plus_1_EF"]],
  Baseline_plus_all_EF = cumulative_metadata$feature_sets[["Baseline_plus_5_EF"]]
)

stopifnot(
  identical(
    feature_sets$Baseline_plus_init_auth,
    c(baseline_features, "years_since_init_marketing_auth")
  ),
  setequal(
    feature_sets$Baseline_plus_all_EF,
    c(baseline_features, engineered_features)
  ),
  identical(lengths(feature_sets), c(Baseline = 10L, Baseline_plus_init_auth = 11L, Baseline_plus_all_EF = 15L))
)

model_names <- c("Ridge", "Random_Forest", "XGBoost")

classification_threshold <- individual_metadata$threshold

stopifnot(classification_threshold == 0.5)

# ============================================================
# 6. HYPERPARAMETERS SELECTED BY CROSS-VALIDATION
# ============================================================

tuning_source <- list(
  Baseline = NULL,
  Baseline_plus_init_auth = list(
    table = cumulative_tuning,
    feature_set = "Baseline_plus_1_EF"
  ),
  Baseline_plus_all_EF = list(
    table = cumulative_tuning,
    feature_set = "Baseline_plus_5_EF"
  )
)

get_best_tune <- function(scenario, model_name) {

  if (scenario == "Baseline") {
    return(
      baseline_metadata$comparison_models[[model_name]][["RF_top_10"]]$bestTune
    )
  }

  src <- tuning_source[[scenario]]
  row <- src$table[
    src$table$model == model_name &
      src$table$feature_set == src$feature_set,
  ]

  stopifnot(nrow(row) == 1)

  switch(
    model_name,
    Ridge = data.frame(alpha = row$alpha, lambda = row$lambda),
    Random_Forest = data.frame(mtry = row$mtry),
    XGBoost = data.frame(nrounds = row$nrounds, max_depth = row$max_depth)
  )
}

best_tunes <- lapply(
  setNames(names(feature_sets), names(feature_sets)),
  function(scenario) {
    lapply(
      setNames(model_names, model_names),
      function(model_name) get_best_tune(scenario, model_name)
    )
  }
)

# The single-EF scenario was tuned twice (individual and cumulative
# analyses); both must agree.

for (model_name in model_names) {

  individual_row <- individual_tuning[
    individual_tuning$model == model_name &
      individual_tuning$feature_set == "Baseline_years_since_init_marketing_auth",
  ]

  cumulative_tune <- best_tunes$Baseline_plus_init_auth[[model_name]]

  stopifnot(
    isTRUE(all.equal(
      unlist(individual_row[names(cumulative_tune)]),
      unlist(cumulative_tune),
      check.attributes = FALSE
    ))
  )
}

tuning_table <- rbindlist(
  lapply(names(best_tunes), function(scenario) {
    rbindlist(
      lapply(model_names, function(model_name) {
        data.table(
          feature_set = scenario,
          model = model_name,
          best_tunes[[scenario]][[model_name]]
        )
      }),
      fill = TRUE
    )
  }),
  fill = TRUE
)

print(tuning_table)

# ============================================================
# 7. PREPROCESSING
# ============================================================

# Identical to make_ef_recipe() in 06_modeling_cumulative_EF.R.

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
# 8. FINAL MODEL TRAINING AND TEST PREDICTION
# ============================================================

# Each model is refit on the full training set with its
# CV-selected hyperparameters and scored once on the test set.

xgb_params <- function(max_depth) {
  list(
    objective = "binary:logistic",
    eval_metric = "auc",
    max_depth = max_depth,
    eta = 0.1,
    gamma = 0,
    colsample_bytree = 0.8,
    min_child_weight = 1,
    subsample = 0.8,
    nthread = 2
  )
}

xgb_matrix <- function(prepped_recipe, data) {

  baked <- recipes::bake(prepped_recipe, new_data = data)

  x <- as.matrix(baked[, names(baked) != "serious"])
  storage.mode(x) <- "double"

  stopifnot(all(is.finite(x)))

  x
}

fit_and_predict <- function(features, model_name, tune, scenario) {

  model_key <- paste(scenario, model_name, sep = "_")

  train_data <- train_ef[, c("serious", features)]
  test_data <- test_ef[, c("serious", features)]

  rec <- make_ef_recipe(train_data, model_name)

  set.seed(2026)

  if (model_name == "XGBoost") {

    prepped <- recipes::prep(rec, training = train_data, retain = TRUE)

    x_train <- xgb_matrix(prepped, train_data)
    x_test <- xgb_matrix(prepped, test_data)

    stopifnot(identical(colnames(x_train), colnames(x_test)))

    booster <- xgboost::xgb.train(
      params = xgb_params(tune$max_depth),
      data = xgboost::xgb.DMatrix(
        x_train,
        label = as.integer(train_data$serious == "Serious")
      ),
      nrounds = tune$nrounds,
      verbose = 0
    )

    prob <- as.numeric(predict(booster, xgboost::xgb.DMatrix(x_test)))

    xgboost::xgb.save(booster, file.path(model_dir, paste0(model_key, ".json")))
    saveRDS(
      list(recipe = prepped, features = features, tune = tune,
           x_test = x_test, test_ids = test_ef$primaryid,
           positive_class = "Serious"),
      file.path(model_dir, paste0(model_key, "_preprocessing.rds"))
    )

    return(prob)
  }

  no_resampling <- caret::trainControl(
    method = "none",
    classProbs = TRUE
  )

  fit <- if (model_name == "Ridge") {

    caret::train(
      rec,
      data = train_data,
      method = "glmnet",
      metric = "ROC",
      trControl = no_resampling,
      tuneGrid = tune,
      standardize = TRUE
    )

  } else {

    caret::train(
      rec,
      data = train_data,
      method = "rf",
      metric = "ROC",
      trControl = no_resampling,
      tuneGrid = tune,
      ntree = 500,
      importance = FALSE
    )
  }

  saveRDS(fit, file.path(model_dir, paste0(model_key, ".rds")))

  as.numeric(predict(fit, newdata = test_data, type = "prob")[, "Serious"])
}

test_predictions <- rbindlist(
  lapply(names(feature_sets), function(scenario) {
    rbindlist(
      lapply(model_names, function(model_name) {

        cat("Fitting:", scenario, "-", model_name, "\n")

        prob <- fit_and_predict(
          feature_sets[[scenario]],
          model_name,
          best_tunes[[scenario]][[model_name]],
          scenario = scenario
        )

        stopifnot(length(prob) == nrow(test_ef), !anyNA(prob))

        data.table(
          primaryid = test_ef$primaryid,
          feature_set = scenario,
          model = model_name,
          obs = test_ef$serious,
          Serious = prob,
          NonSerious = 1 - prob
        )
      })
    )
  })
)

# ============================================================
# 9. PERFORMANCE METRICS
# ============================================================

# Definitions match 06_modeling_cumulative_EF.R. Serious is the
# positive class for ROC-AUC and sensitivity; precision, F1 and AP
# refer to the NonSerious minority class.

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

# Rank-based AUC (Mann-Whitney), equivalent to pROC and fast enough
# for bootstrap resampling.
rank_auc <- function(obs, prob_serious) {

  is_pos <- obs == "Serious"
  n_pos <- sum(is_pos)
  n_neg <- sum(!is_pos)

  ranks <- rank(prob_serious)

  (sum(ranks[is_pos]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
}

calculate_metrics <- function(obs, prob_serious) {

  predicted <- ifelse(
    prob_serious >= classification_threshold,
    "Serious",
    "NonSerious"
  )

  tp <- sum(obs == "Serious" & predicted == "Serious")
  tn <- sum(obs == "NonSerious" & predicted == "NonSerious")
  fp <- sum(obs == "NonSerious" & predicted == "Serious")
  fn <- sum(obs == "Serious" & predicted == "NonSerious")

  sensitivity <- tp / (tp + fn)
  specificity <- tn / (tn + fp)

  precision_ns <- ifelse(tn + fn == 0, 0, tn / (tn + fn))

  f1_ns <- ifelse(
    precision_ns + specificity == 0,
    0,
    2 * precision_ns * specificity / (precision_ns + specificity)
  )

  c(
    ROC_AUC = rank_auc(obs, prob_serious),
    Accuracy = (tp + tn) / length(obs),
    Sensitivity = sensitivity,
    Specificity = specificity,
    Balanced_Accuracy = (sensitivity + specificity) / 2,
    Precision_NonSerious = precision_ns,
    F1_NonSerious = f1_ns,
    AP_NonSerious = average_precision(obs, 1 - prob_serious),
    TP_Serious = tp,
    FN_Serious = fn,
    TN_NonSerious = tn,
    FP_NonSerious = fp
  )
}

test_metrics <- test_predictions[
  ,
  as.list(calculate_metrics(obs, Serious)),
  by = .(feature_set, model)
]

for (i in seq_len(nrow(test_metrics))) {

  p <- test_predictions[
    feature_set == test_metrics$feature_set[i] &
      model == test_metrics$model[i]
  ]

  proc_auc <- as.numeric(pROC::auc(pROC::roc(
    p$obs, p$Serious,
    levels = c("NonSerious", "Serious"),
    direction = "<",
    quiet = TRUE
  )))

  stopifnot(abs(proc_auc - test_metrics$ROC_AUC[i]) < 1e-10)
}

print(test_metrics, digits = 4)

# ============================================================
# 10. UNCERTAINTY: BOOTSTRAP CONFIDENCE INTERVALS
# ============================================================

# Stratified paired bootstrap: each replicate resamples test reports
# within class, and all nine models are scored on the same replicate,
# so differences between scenarios are paired.

serious_idx <- which(test_ef$serious == "Serious")
nonserious_idx <- which(test_ef$serious == "NonSerious")

prediction_matrix <- dcast(
  test_predictions,
  primaryid ~ model + feature_set,
  value.var = "Serious"
)

prediction_matrix <- prediction_matrix[match(test_ef$primaryid, primaryid)]

stopifnot(identical(prediction_matrix$primaryid, test_ef$primaryid))

model_keys <- setdiff(names(prediction_matrix), "primaryid")

set.seed(2026)

bootstrap_metrics <- rbindlist(
  lapply(seq_len(n_bootstrap), function(b) {

    idx <- c(
      sample(serious_idx, replace = TRUE),
      sample(nonserious_idx, replace = TRUE)
    )

    obs_b <- test_ef$serious[idx]

    rbindlist(
      lapply(model_keys, function(key) {
        as.data.table(as.list(c(
          replicate = b,
          calculate_metrics(obs_b, prediction_matrix[[key]][idx])[metric_names]
        )))[, key := key]
      })
    )
  })
)

key_lookup <- unique(test_predictions[, .(feature_set, model)])
key_lookup[, key := paste(model, feature_set, sep = "_")]

stopifnot(setequal(key_lookup$key, model_keys))

bootstrap_metrics <- merge(bootstrap_metrics, key_lookup, by = "key")

bootstrap_long <- melt(
  bootstrap_metrics,
  id.vars = c("replicate", "feature_set", "model"),
  measure.vars = metric_names,
  variable.name = "metric"
)

metric_ci <- bootstrap_long[
  ,
  .(
    CI_lower = quantile(value, 0.025, na.rm = TRUE),
    CI_upper = quantile(value, 0.975, na.rm = TRUE)
  ),
  by = .(feature_set, model, metric)
]

test_metrics_long <- melt(
  test_metrics,
  id.vars = c("feature_set", "model"),
  measure.vars = metric_names,
  variable.name = "metric",
  value.name = "estimate"
)

test_results <- merge(
  test_metrics_long,
  metric_ci,
  by = c("feature_set", "model", "metric")
)

# ============================================================
# 11. DIFFERENCES FROM BASELINE
# ============================================================

baseline_boot <- bootstrap_long[
  feature_set == "Baseline",
  .(replicate, model, metric, baseline_value = value)
]

delta_boot <- merge(
  bootstrap_long[feature_set != "Baseline"],
  baseline_boot,
  by = c("replicate", "model", "metric")
)

delta_boot[, delta := value - baseline_value]

delta_ci <- delta_boot[
  ,
  .(
    CI_lower = quantile(delta, 0.025, na.rm = TRUE),
    CI_upper = quantile(delta, 0.975, na.rm = TRUE),
    share_improved = mean(delta > 0, na.rm = TRUE)
  ),
  by = .(feature_set, model, metric)
]

baseline_estimates <- test_metrics_long[
  feature_set == "Baseline",
  .(model, metric, baseline_estimate = estimate)
]

delta_results <- merge(
  test_metrics_long[feature_set != "Baseline"],
  baseline_estimates,
  by = c("model", "metric")
)

delta_results[, delta := estimate - baseline_estimate]

delta_results <- merge(
  delta_results,
  delta_ci,
  by = c("feature_set", "model", "metric")
)

# DeLong test for paired ROC-AUC differences.

delong_results <- rbindlist(
  lapply(setdiff(names(feature_sets), "Baseline"), function(scenario) {
    rbindlist(
      lapply(model_names, function(model_name) {

        base <- test_predictions[feature_set == "Baseline" & model == model_name]
        ext <- test_predictions[feature_set == scenario & model == model_name]

        stopifnot(identical(base$primaryid, ext$primaryid))

        roc_base <- pROC::roc(
          base$obs, base$Serious,
          levels = c("NonSerious", "Serious"),
          direction = "<",
          quiet = TRUE
        )

        roc_ext <- pROC::roc(
          ext$obs, ext$Serious,
          levels = c("NonSerious", "Serious"),
          direction = "<",
          quiet = TRUE
        )

        test <- pROC::roc.test(roc_ext, roc_base, method = "delong", paired = TRUE)

        data.table(
          feature_set = scenario,
          model = model_name,
          metric = "ROC_AUC",
          DeLong_p_value = test$p.value
        )
      })
    )
  })
)

delta_results <- merge(
  delta_results,
  delong_results,
  by = c("feature_set", "model", "metric"),
  all.x = TRUE
)

setorder(delta_results, metric, model, feature_set)

print(
  delta_results[
    metric %in% c("ROC_AUC", "Balanced_Accuracy", "F1_NonSerious", "AP_NonSerious")
  ],
  digits = 4
)

# ============================================================
# 12. COMPARISON WITH CROSS-VALIDATION
# ============================================================

cv_lookup <- data.table(
  feature_set = names(feature_sets),
  cv_feature_set = c("Baseline", "Baseline_plus_1_EF", "Baseline_plus_5_EF")
)

cv_vs_test <- merge(
  as.data.table(cumulative_cv)[
    feature_set %in% cv_lookup$cv_feature_set,
    .(model, cv_feature_set = feature_set, CV_ROC_AUC = ROC_AUC,
      CV_AP_NonSerious = AP_NonSerious, CV_F1_NonSerious = F1_NonSerious)
  ],
  cv_lookup,
  by = "cv_feature_set"
)

cv_vs_test <- merge(
  cv_vs_test,
  test_metrics[, .(feature_set, model, Test_ROC_AUC = ROC_AUC,
                   Test_AP_NonSerious = AP_NonSerious,
                   Test_F1_NonSerious = F1_NonSerious)],
  by = c("feature_set", "model")
)

cv_vs_test[, cv_feature_set := NULL]

print(cv_vs_test, digits = 4)

# ============================================================
# 13. VISUALIZATION
# ============================================================

plot_metrics <- c("ROC_AUC", "Balanced_Accuracy", "F1_NonSerious", "AP_NonSerious")

scenario_labels <- c(
  Baseline = "Baseline",
  Baseline_plus_init_auth = "+ years since\nmarketing auth.",
  Baseline_plus_all_EF = "+ all EF"
)

absolute_plot_data <- test_results[metric %in% plot_metrics]
absolute_plot_data[, scenario := factor(scenario_labels[feature_set], levels = scenario_labels)]
absolute_plot_data[, metric := factor(metric, levels = plot_metrics)]

p_absolute <- ggplot(
  absolute_plot_data,
  aes(x = scenario, y = estimate, colour = model)
) +
  geom_pointrange(
    aes(ymin = CI_lower, ymax = CI_upper),
    position = position_dodge(width = 0.5)
  ) +
  facet_wrap(~ metric, scales = "free_y", ncol = 2) +
  labs(
    title = "Test set performance (95% bootstrap CI)",
    x = NULL,
    y = "Test set score",
    colour = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(p_absolute)

delta_plot_data <- delta_results[metric %in% plot_metrics]
delta_plot_data[, scenario := factor(scenario_labels[feature_set], levels = scenario_labels[-1])]
delta_plot_data[, metric := factor(metric, levels = plot_metrics)]

p_delta <- ggplot(
  delta_plot_data,
  aes(x = scenario, y = delta, colour = model)
) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey50") +
  geom_pointrange(
    aes(ymin = CI_lower, ymax = CI_upper),
    position = position_dodge(width = 0.5)
  ) +
  facet_wrap(~ metric, scales = "free_y", ncol = 2) +
  labs(
    title = "Change from Baseline on the test set (95% paired bootstrap CI)",
    x = NULL,
    y = "Difference from Baseline",
    colour = "Model"
  ) +
  theme_minimal() +
  theme(legend.position = "bottom")

print(p_delta)

# ============================================================
# 14. RESULTS EXPORT
# ============================================================

fwrite(test_metrics, file.path(output_dir, "test_metrics.csv"))
fwrite(test_results, file.path(output_dir, "test_metrics_with_ci.csv"))
fwrite(delta_results, file.path(output_dir, "test_delta_vs_baseline.csv"))
fwrite(cv_vs_test, file.path(output_dir, "cv_vs_test.csv"))
fwrite(tuning_table, file.path(output_dir, "test_hyperparameters.csv"))

fwrite(
  test_predictions[, .(primaryid, feature_set, model, obs, prob_serious = Serious)],
  file.path(output_dir, "test_predictions.csv"),
  quote = TRUE
)

ggsave(
  file.path(output_dir, "test_performance.png"),
  p_absolute,
  width = 11,
  height = 8,
  dpi = 300
)

ggsave(
  file.path(output_dir, "test_delta_vs_baseline.png"),
  p_delta,
  width = 11,
  height = 8,
  dpi = 300
)

saveRDS(
  list(
    feature_sets = feature_sets,
    models = model_names,
    hyperparameters = best_tunes,
    train_ids = train_ids,
    test_ids = test_ids,
    threshold = classification_threshold,
    n_bootstrap = n_bootstrap,
    seed = 2026
  ),
  file.path(output_dir, "test_metadata.rds")
)

writeLines(
  capture.output(sessionInfo()),
  file.path(output_dir, "r_session_info.txt")
)

