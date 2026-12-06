# ============================================================
# MODEL INTERPRETABILITY
# ============================================================
# Requires the updated 07_test_set_evaluation.R outputs.
# No model fitting, tuning, or changes to the held-out split.

# Sections 1-3: SHAP for the Baseline + all EF XGBoost model and
# built-in tree importance for all three scenarios.
# Sections 4-8: SHAP summed per original feature for all three
# scenarios, permutation importance for all three algorithms,
# and figures. SHAP and permutation importance describe model
# behaviour, not causal effects.

library(data.table)
library(bit64)
library(caret)
library(recipes)
library(glmnet)
library(randomForest)
library(xgboost)
library(ggplot2)

input_dir <- "analysis_data/test_set_evaluation"
model_dir <- file.path(input_dir, "models")
output_dir <- "analysis_data/model_interpretability"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

metadata <- readRDS(file.path(input_dir, "test_metadata.rds"))
predictions <- fread(file.path(input_dir, "test_predictions.csv"),
                     colClasses = c(primaryid = "character"))
scenario <- "Baseline_plus_all_EF"
key <- paste(scenario, "XGBoost", sep = "_")

# ============================================================
# 1. LOAD AND VERIFY THE FINAL EXTENDED XGBOOST MODEL
# ============================================================

booster <- xgboost::xgb.load(file.path(model_dir, paste0(key, ".json")))
artifact <- readRDS(file.path(model_dir, paste0(key, "_preprocessing.rds")))
x_test <- artifact$x_test

reference <- predictions[feature_set == scenario & model == "XGBoost"]
stopifnot(
  identical(artifact$features, metadata$feature_sets[[scenario]]),
  identical(artifact$tune, metadata$hyperparameters[[scenario]][["XGBoost"]]),
  identical(as.character(artifact$test_ids), as.character(metadata$test_ids)),
  !anyDuplicated(reference$primaryid),
  setequal(reference$primaryid, as.character(artifact$test_ids)),
  nrow(x_test) == length(artifact$test_ids),
  artifact$positive_class == "Serious",
  all(is.finite(x_test))
)
reference <- reference[match(as.character(artifact$test_ids), primaryid)]
dtest <- xgboost::xgb.DMatrix(x_test)
prob <- as.numeric(predict(booster, dtest))
stopifnot(max(abs(prob - reference$prob_serious)) < 1e-6)

# ============================================================
# 2. SHAP: ENCODED PREDICTORS
# ============================================================
# Contributions are on the Serious-class log-odds scale.
# Mean absolute SHAP measures magnitude, not direction or causality.

contributions <- as.matrix(predict(booster, dtest, predcontrib = TRUE))
margin <- as.numeric(predict(booster, dtest, outputmargin = TRUE))
stopifnot(nrow(contributions) == nrow(x_test),
          ncol(contributions) == ncol(x_test) + 1L,
          max(abs(rowSums(contributions) - margin)) < 1e-3)
shap <- contributions[, seq_len(ncol(x_test)), drop = FALSE]
colnames(shap) <- colnames(x_test)

shap_summary <- data.table(
  feature = colnames(shap),
  mean_absolute_SHAP = colMeans(abs(shap))
)
setorder(shap_summary, -mean_absolute_SHAP, feature)
shap_summary[, rank := seq_len(.N)]
fwrite(shap_summary, file.path(output_dir, "xgb_extended_shap_summary.csv"))

p <- ggplot(head(shap_summary, 20),
            aes(x = reorder(feature, mean_absolute_SHAP), y = mean_absolute_SHAP)) +
  geom_col() + coord_flip() +
  labs(x = NULL, y = "Mean absolute SHAP (log-odds)",
       title = "Extended XGBoost: test-set SHAP importance") +
  theme_minimal()
ggsave(file.path(output_dir, "xgb_extended_shap_importance.png"),
       p, width = 9, height = 6, dpi = 300)

# ============================================================
# 3. TREE FEATURE IMPORTANCE
# ============================================================
# XGBoost: split gain. RF: mean decrease in Gini impurity.
# These measures are not numerically comparable to each other or SHAP.
# RF in script 07 was fitted with importance = FALSE, so OOB
# permutation importance is not available; Gini is retained instead.

importance <- rbindlist(lapply(names(metadata$feature_sets), function(s) {
  xgb_key <- paste(s, "XGBoost", sep = "_")
  xgb_model <- xgboost::xgb.load(file.path(model_dir, paste0(xgb_key, ".json")))
  xgb_artifact <- readRDS(file.path(model_dir, paste0(xgb_key, "_preprocessing.rds")))
  vi_xgb <- xgboost::xgb.importance(
    feature_names = colnames(xgb_artifact$x_test), model = xgb_model
  )
  xgb_table <- data.table(feature_set = s, model = "XGBoost",
                          feature = vi_xgb$Feature, importance = vi_xgb$Gain,
                          measure = "Gain")

  rf_key <- paste(s, "Random_Forest", sep = "_")
  rf <- readRDS(file.path(model_dir, paste0(rf_key, ".rds")))
  vi_rf <- randomForest::importance(rf$finalModel, type = 2)
  rf_table <- data.table(feature_set = s, model = "Random_Forest",
                         feature = rownames(vi_rf), importance = as.numeric(vi_rf[, 1]),
                         measure = "MeanDecreaseGini")
  rbindlist(list(xgb_table, rf_table))
}), fill = TRUE)
setorder(importance, feature_set, model, -importance)
fwrite(importance, file.path(output_dir, "tree_feature_importance.csv"))

# ============================================================
# 4. TEST DATA AND ALL FINAL MODELS
# ============================================================
# Raw test data are needed for permutation importance.
# Preparation is identical to 07_test_set_evaluation.R.

ef_data <- as.data.frame(readRDS("analysis_data/analysis_data_engineered.rds"))
ef_data$malignancy_group <- NULL
ef_data$primaryid <- as.character(ef_data$primaryid)
ef_data$report_date <- as.Date(as.character(ef_data$fda_dt), format = "%Y%m%d")
ef_data$report_year <- as.integer(format(ef_data$report_date, "%Y"))
ef_data$serious <- factor(
  ifelse(ef_data$serious == 1, "Serious", "NonSerious"),
  levels = c("Serious", "NonSerious")
)
ef_data$pediatric_approval_status <- as.factor(ef_data$pediatric_approval_status)

test_ids <- as.character(metadata$test_ids)
test_ef <- ef_data[match(test_ids, ef_data$primaryid), , drop = FALSE]
stopifnot(identical(test_ef$primaryid, test_ids), nrow(test_ef) == 822)

model_names <- c("Ridge", "Random_Forest", "XGBoost")
scenario_labels <- c(
  Baseline = "Baseline",
  Baseline_plus_init_auth = "Baseline + 1 EF",
  Baseline_plus_all_EF = "Baseline + all EF"
)
stopifnot(identical(names(metadata$feature_sets), names(scenario_labels)))

xgb_matrix <- function(prepped_recipe, data) {
  baked <- recipes::bake(prepped_recipe, new_data = data)
  x <- as.matrix(baked[, names(baked) != "serious"])
  storage.mode(x) <- "double"
  stopifnot(all(is.finite(x)))
  x
}

load_final_model <- function(s, m) {
  k <- paste(s, m, sep = "_")
  if (m == "XGBoost") {
    return(list(
      booster = xgboost::xgb.load(file.path(model_dir, paste0(k, ".json"))),
      artifact = readRDS(file.path(model_dir, paste0(k, "_preprocessing.rds")))
    ))
  }
  readRDS(file.path(model_dir, paste0(k, ".rds")))
}

predict_serious <- function(model, m, data) {
  if (m == "XGBoost") {
    x <- xgb_matrix(model$artifact$recipe, data)
    return(as.numeric(predict(model$booster, xgboost::xgb.DMatrix(x))))
  }
  as.numeric(predict(model, newdata = data, type = "prob")[, "Serious"])
}

final_models <- lapply(
  setNames(names(scenario_labels), names(scenario_labels)),
  function(s) lapply(setNames(model_names, model_names), function(m) load_final_model(s, m))
)

# Loaded models must reproduce the 07 test-set predictions, and the
# rebuilt test data must reproduce the saved XGBoost input matrices.

for (s in names(final_models)) {
  test_data <- test_ef[, c("serious", metadata$feature_sets[[s]])]
  stopifnot(identical(
    xgb_matrix(final_models[[s]]$XGBoost$artifact$recipe, test_data),
    final_models[[s]]$XGBoost$artifact$x_test
  ))
  for (m in model_names) {
    saved_prob <- predictions[feature_set == s & model == m][
      match(test_ids, primaryid), prob_serious
    ]
    stopifnot(max(abs(predict_serious(final_models[[s]][[m]], m, test_data) - saved_prob)) < 1e-6)
  }
}

message("All nine final models reproduce the 07 test-set predictions.")

# Mann-Whitney ROC-AUC with Serious as the positive class.

roc_auc <- function(obs, p) {
  pos <- obs == "Serious"
  r <- rank(p)
  (sum(r[pos]) - sum(pos) * (sum(pos) + 1) / 2) / (sum(pos) * sum(!pos))
}

# ============================================================
# 5. SHAP PER ORIGINAL FEATURE: ALL THREE SCENARIOS
# ============================================================
# Encoded columns (one-hot levels, missingness indicators) are mapped
# back to their original feature. SHAP values are additive, so the
# contribution of an original feature is the sum over its columns.

map_to_feature <- function(columns, features) {
  vapply(columns, function(col) {
    hits <- features[
      col == features |
        startsWith(col, paste0(features, "_")) |
        col == paste0("na_ind_", features)
    ]
    if (length(hits) == 0) return(NA_character_)
    hits[which.max(nchar(hits))]
  }, character(1))
}

shap_results <- lapply(names(final_models), function(s) {

  model <- final_models[[s]]$XGBoost
  x_s <- model$artifact$x_test
  dmat <- xgboost::xgb.DMatrix(x_s)

  contrib <- as.matrix(predict(model$booster, dmat, predcontrib = TRUE))
  stopifnot(max(abs(rowSums(contrib) -
                      predict(model$booster, dmat, outputmargin = TRUE))) < 1e-3)

  contrib <- contrib[, seq_len(ncol(x_s)), drop = FALSE]
  colnames(contrib) <- colnames(x_s)

  feature_of <- map_to_feature(colnames(contrib), metadata$feature_sets[[s]])
  stopifnot(!anyNA(feature_of))

  by_feature <- sapply(
    split(seq_along(feature_of), feature_of),
    function(j) rowSums(contrib[, j, drop = FALSE])
  )

  is_binary <- apply(x_s, 2, function(v) all(v %in% c(0, 1)))

  # Direction: mean SHAP among reports with the level present
  # (binary columns) or rank correlation with the value (numeric).

  columns <- data.table(
    feature_set = s,
    column = colnames(contrib),
    feature = feature_of,
    mean_abs_SHAP = colMeans(abs(contrib)),
    n_present = ifelse(is_binary, colSums(x_s == 1), NA_real_),
    mean_SHAP_when_present = vapply(seq_len(ncol(contrib)), function(j) {
      if (!is_binary[j] || !any(x_s[, j] == 1)) return(NA_real_)
      mean(contrib[x_s[, j] == 1, j])
    }, numeric(1)),
    spearman_value_vs_SHAP = vapply(seq_len(ncol(contrib)), function(j) {
      if (is_binary[j] || sd(x_s[, j]) == 0) return(NA_real_)
      suppressWarnings(cor(x_s[, j], contrib[, j], method = "spearman"))
    }, numeric(1))
  )

  list(
    features = data.table(
      feature_set = s,
      feature = colnames(by_feature),
      mean_abs_SHAP = colMeans(abs(by_feature))
    ),
    columns = columns,
    shap = contrib,
    x_test = x_s
  )
})

names(shap_results) <- names(final_models)

shap_features <- rbindlist(lapply(shap_results, `[[`, "features"))
shap_features[, rank := frank(-mean_abs_SHAP), by = feature_set]
setorder(shap_features, feature_set, rank)

shap_columns <- rbindlist(lapply(shap_results, `[[`, "columns"))
setorder(shap_columns, feature_set, -mean_abs_SHAP)

print(
  dcast(shap_features, feature ~ feature_set, value.var = "mean_abs_SHAP")[
    order(-Baseline_plus_init_auth)
  ],
  digits = 3
)

# ============================================================
# 6. PERMUTATION IMPORTANCE: ALL THREE ALGORITHMS
# ============================================================
# Each original feature is shuffled across test reports while the
# others are kept fixed; all encoded columns of that feature are
# therefore permuted jointly. Importance = full-model ROC-AUC minus
# the mean ROC-AUC over the permutations. Unlike built-in importance,
# this measure is comparable across algorithms.

n_permutations <- 20

permutation_importance <- rbindlist(lapply(names(final_models), function(s) {

  features <- metadata$feature_sets[[s]]
  test_data <- test_ef[, c("serious", features)]

  rbindlist(lapply(model_names, function(m) {

    model <- final_models[[s]][[m]]
    full_auc <- roc_auc(test_data$serious, predict_serious(model, m, test_data))

    message("Permutation importance: ", s, " - ", m)

    rbindlist(lapply(features, function(f) {

      set.seed(2026)

      permuted_auc <- vapply(seq_len(n_permutations), function(i) {
        shuffled <- test_data
        shuffled[[f]] <- sample(shuffled[[f]])
        roc_auc(shuffled$serious, predict_serious(model, m, shuffled))
      }, numeric(1))

      data.table(
        feature_set = s,
        model = m,
        feature = f,
        full_ROC_AUC = full_auc,
        mean_AUC_decrease = full_auc - mean(permuted_auc),
        sd_AUC_decrease = sd(full_auc - permuted_auc)
      )
    }))
  }))
}))

permutation_importance[, rank := frank(-mean_AUC_decrease), by = .(feature_set, model)]
setorder(permutation_importance, feature_set, model, rank)

print(
  dcast(
    permutation_importance[model == "Random_Forest"],
    feature ~ feature_set,
    value.var = "mean_AUC_decrease"
  )[order(-Baseline_plus_init_auth)],
  digits = 3
)

# ============================================================
# 7. FIGURES
# ============================================================

feature_order <- shap_features[
  feature_set == "Baseline_plus_all_EF"
][order(mean_abs_SHAP), feature]

plot_shap <- copy(shap_features)
plot_shap[, scenario_label := factor(scenario_labels[feature_set], levels = scenario_labels)]
plot_shap[, feature := factor(feature, levels = feature_order)]

p_shap <- ggplot(plot_shap, aes(x = feature, y = mean_abs_SHAP, fill = scenario_label)) +
  geom_col(position = position_dodge(width = 0.85, preserve = "single"), width = 0.8) +
  coord_flip() +
  labs(
    title = "XGBoost: global SHAP feature importance",
    subtitle = "Mean absolute SHAP value per original feature, 822 test reports",
    x = NULL,
    y = "Mean |SHAP| (log-odds)",
    fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

plot_perm <- copy(permutation_importance)
plot_perm[, scenario_label := factor(scenario_labels[feature_set], levels = scenario_labels)]
plot_perm[, feature := factor(feature, levels = feature_order)]
plot_perm[, model := factor(gsub("_", " ", model), levels = c("Ridge", "Random Forest", "XGBoost"))]

p_perm <- ggplot(plot_perm, aes(x = feature, y = mean_AUC_decrease, fill = scenario_label)) +
  geom_col(position = position_dodge(width = 0.85, preserve = "single"), width = 0.8) +
  geom_hline(yintercept = 0, linewidth = 0.3) +
  coord_flip() +
  facet_wrap(~ model, nrow = 1) +
  labs(
    title = "Permutation importance on the test set",
    subtitle = paste0("Mean decrease in ROC-AUC after shuffling one feature (",
                      n_permutations, " permutations)"),
    x = NULL,
    y = "Decrease in ROC-AUC",
    fill = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")

# SHAP values per test report for the 15 most influential encoded
# columns. Colour is 0/1 for indicator columns and the within-column
# rank (0-1) for numeric columns.

summary_data <- rbindlist(lapply(c("Baseline", "Baseline_plus_init_auth"), function(s) {

  res <- shap_results[[s]]
  top <- shap_columns[feature_set == s][order(-mean_abs_SHAP)][1:15, column]

  rbindlist(lapply(top, function(col) {
    v <- res$x_test[, col]
    data.table(
      scenario_label = scenario_labels[[s]],
      column = col,
      SHAP = res$shap[, col],
      value = if (all(v %in% c(0, 1))) v else (rank(v) - 1) / (length(v) - 1),
      importance = mean(abs(res$shap[, col]))
    )
  }))
}))

summary_data[, scenario_label := factor(scenario_label, levels = scenario_labels[1:2])]
summary_data[, column_label := reorder(paste(column, scenario_label, sep = "___"), importance)]

p_summary <- ggplot(summary_data, aes(x = SHAP, y = column_label, colour = value)) +
  geom_vline(xintercept = 0, linewidth = 0.3) +
  geom_jitter(width = 0, height = 0.2, size = 0.7, alpha = 0.6) +
  scale_y_discrete(labels = function(x) sub("___.*$", "", x)) +
  scale_colour_gradient(low = "#2c7bb6", high = "#d7191c", breaks = c(0, 1),
                        labels = c("low / absent", "high / present")) +
  facet_wrap(~ scenario_label, scales = "free_y") +
  labs(
    title = "XGBoost: SHAP values per test report",
    subtitle = "Positive values push towards Serious, negative towards NonSerious",
    x = "SHAP value (log-odds)",
    y = NULL,
    colour = "Feature value"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

# ============================================================
# 8. EXPORT OF ALL-SCENARIO RESULTS
# ============================================================

fwrite(shap_features, file.path(output_dir, "xgb_shap_feature_importance.csv"))
fwrite(shap_columns, file.path(output_dir, "xgb_shap_encoded_columns.csv"))
fwrite(permutation_importance, file.path(output_dir, "permutation_importance.csv"))

ggsave(file.path(output_dir, "xgb_shap_importance.png"), p_shap,
       width = 9, height = 6, dpi = 300)
ggsave(file.path(output_dir, "permutation_importance.png"), p_perm,
       width = 13, height = 6, dpi = 300)
ggsave(file.path(output_dir, "xgb_shap_summary.png"), p_summary,
       width = 13, height = 7, dpi = 300)

# ============================================================
# 9. SAVE METADATA AND INSPECT RESULTS
# ============================================================

saveRDS(list(feature_set = scenario, features = artifact$features,
             hyperparameters = artifact$tune, test_ids = artifact$test_ids,
             positive_class = "Serious", shap_scale = "log-odds",
             max_prediction_difference = max(abs(prob - reference$prob_serious)),
             source_model = key,
             all_feature_sets = metadata$feature_sets,
             n_permutations = n_permutations,
             permutation_seed = 2026),
        file.path(output_dir, "interpretability_metadata.rds"))
writeLines(capture.output(sessionInfo()), file.path(output_dir, "r_session_info.txt"))
print(head(shap_summary, 20))
message("Interpretability results saved to: ", normalizePath(output_dir))
