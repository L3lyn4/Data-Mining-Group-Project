# ============================================================
# MODEL INTERPRETABILITY
# ============================================================

# Objective:
# Explain the final models evaluated in 07_test_set_evaluation.R
# for the three agreed scenarios:
#   1. Baseline (RF_top_10)
#   2. Baseline + years_since_init_marketing_auth
#   3. Baseline + all five engineered features

# Methods:
#   - TreeSHAP for XGBoost: contribution of each predictor to each
#     test-set prediction (log-odds scale), summed per original feature.
#   - Permutation importance for all three algorithms: decrease in
#     test-set ROC-AUC when one original feature is randomly shuffled.

# Models are loaded from 07, not refitted, so explanations refer to
# exactly the evaluated models. Interpretation does not influence
# model selection. SHAP and permutation importance describe model
# behaviour, not causal effects.

# Requires analysis_data/test_set_evaluation/test_models.rds
# (run 07_test_set_evaluation.R first).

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
library(ggplot2)

set.seed(2026)

n_permutations <- 20

output_dir <- "analysis_data/model_interpretability"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

scenario_labels <- c(
  Baseline = "Baseline",
  Baseline_plus_init_auth = "Baseline + 1 EF",
  Baseline_plus_all_EF = "Baseline + all EF"
)

# ============================================================
# 2. LOAD MODELS AND TEST DATA
# ============================================================

saved <- readRDS("analysis_data/test_set_evaluation/test_models.rds")

models <- saved$models
feature_sets <- saved$feature_sets
test_ef <- saved$test_data

test_predictions <- fread(
  "analysis_data/test_set_evaluation/test_predictions.csv",
  colClasses = c(primaryid = "character")
)

model_names <- c("Ridge", "Random_Forest", "XGBoost")

stopifnot(
  identical(names(models), names(scenario_labels)),
  all(sapply(models, function(m) identical(names(m), model_names))),
  nrow(test_ef) == 822,
  identical(levels(test_ef$serious), c("Serious", "NonSerious"))
)

# ============================================================
# 3. PREDICTION FUNCTIONS AND REPRODUCIBILITY CHECK
# ============================================================

xgb_matrix <- function(prepped_recipe, data) {

  baked <- recipes::bake(prepped_recipe, new_data = data)

  x <- as.matrix(baked[, names(baked) != "serious"])
  storage.mode(x) <- "double"

  stopifnot(all(is.finite(x)))

  x
}

predict_serious <- function(model, model_name, data) {

  if (model_name == "XGBoost") {
    x <- xgb_matrix(model$recipe, data)
    return(as.numeric(predict(model$booster, xgboost::xgb.DMatrix(x))))
  }

  as.numeric(predict(model, newdata = data, type = "prob")[, "Serious"])
}

# Mann-Whitney ROC-AUC with Serious as the positive class.

roc_auc <- function(obs, prob) {
  pos <- obs == "Serious"
  r <- rank(prob)
  (sum(r[pos]) - sum(pos) * (sum(pos) + 1) / 2) / (sum(pos) * sum(!pos))
}

# Loaded models must reproduce the 07 predictions exactly.

for (scenario in names(models)) {
  for (model_name in model_names) {

    test_data <- test_ef[, c("serious", feature_sets[[scenario]])]
    prob <- predict_serious(models[[scenario]][[model_name]], model_name, test_data)

    saved_prob <- test_predictions[
      feature_set == scenario & model == model_name
    ][match(test_ef$primaryid, primaryid), prob_serious]

    stopifnot(max(abs(prob - saved_prob)) < 1e-6)
  }
}

message("Loaded models reproduce the 07 test-set predictions.")

# ============================================================
# 4. XGBOOST TREESHAP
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

shap_results <- lapply(names(models), function(scenario) {

  model <- models[[scenario]]$XGBoost
  features <- feature_sets[[scenario]]
  test_data <- test_ef[, c("serious", features)]

  x_test <- xgb_matrix(model$recipe, test_data)

  shap <- predict(
    model$booster,
    xgboost::xgb.DMatrix(x_test),
    predcontrib = TRUE
  )

  bias_col <- intersect(c("BIAS", "(Intercept)"), colnames(shap))
  stopifnot(length(bias_col) == 1)

  # Reference value plus contributions equals the predicted log-odds.

  prob <- predict(model$booster, xgboost::xgb.DMatrix(x_test))
  stopifnot(max(abs(rowSums(shap) - qlogis(prob))) < 1e-3)

  shap <- shap[, colnames(shap) != bias_col, drop = FALSE]
  stopifnot(identical(colnames(shap), colnames(x_test)))

  feature_of <- map_to_feature(colnames(shap), features)
  stopifnot(!anyNA(feature_of))

  shap_by_feature <- sapply(
    split(seq_along(feature_of), feature_of),
    function(j) rowSums(shap[, j, drop = FALSE])
  )

  is_binary <- apply(x_test, 2, function(v) all(v %in% c(0, 1)))

  # Direction: mean SHAP among reports with the level present
  # (binary columns) or rank correlation with the value (numeric).

  columns <- data.table(
    feature_set = scenario,
    column = colnames(shap),
    feature = feature_of,
    mean_abs_SHAP = colMeans(abs(shap)),
    n_present = ifelse(is_binary, colSums(x_test == 1), NA_real_),
    mean_SHAP_when_present = vapply(seq_len(ncol(shap)), function(j) {
      if (!is_binary[j] || !any(x_test[, j] == 1)) return(NA_real_)
      mean(shap[x_test[, j] == 1, j])
    }, numeric(1)),
    spearman_value_vs_SHAP = vapply(seq_len(ncol(shap)), function(j) {
      if (is_binary[j] || sd(x_test[, j]) == 0) return(NA_real_)
      suppressWarnings(cor(x_test[, j], shap[, j], method = "spearman"))
    }, numeric(1))
  )

  list(
    features = data.table(
      feature_set = scenario,
      feature = colnames(shap_by_feature),
      mean_abs_SHAP = colMeans(abs(shap_by_feature))
    ),
    columns = columns,
    shap = shap,
    x_test = x_test
  )
})

names(shap_results) <- names(models)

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

# Country of occurrence and reaction count dominate in all scenarios.
# Engineered features gain SHAP importance mainly at the expense of
# drug identity and report year, from which they are partly derived.

# ============================================================
# 5. PERMUTATION IMPORTANCE
# ============================================================

# Each original feature is shuffled across test reports while the
# others are kept fixed; all encoded columns of that feature are
# therefore permuted jointly. Importance = full-model ROC-AUC minus
# the mean ROC-AUC over the permutations.

permutation_importance <- rbindlist(lapply(names(models), function(scenario) {

  features <- feature_sets[[scenario]]
  test_data <- test_ef[, c("serious", features)]

  rbindlist(lapply(model_names, function(model_name) {

    model <- models[[scenario]][[model_name]]
    full_auc <- roc_auc(
      test_data$serious,
      predict_serious(model, model_name, test_data)
    )

    message("Permutation importance: ", scenario, " - ", model_name)

    rbindlist(lapply(features, function(feature) {

      set.seed(2026)

      permuted_auc <- vapply(seq_len(n_permutations), function(i) {
        shuffled <- test_data
        shuffled[[feature]] <- sample(shuffled[[feature]])
        roc_auc(shuffled$serious, predict_serious(model, model_name, shuffled))
      }, numeric(1))

      data.table(
        feature_set = scenario,
        model = model_name,
        feature = feature,
        full_ROC_AUC = full_auc,
        mean_AUC_decrease = full_auc - mean(permuted_auc),
        sd_AUC_decrease = sd(full_auc - permuted_auc)
      )
    }))
  }))
}))

permutation_importance[
  ,
  rank := frank(-mean_AUC_decrease),
  by = .(feature_set, model)
]
setorder(permutation_importance, feature_set, model, rank)

print(
  dcast(
    permutation_importance[model == "Random_Forest"],
    feature ~ feature_set,
    value.var = "mean_AUC_decrease"
  )[order(-Baseline_plus_init_auth)],
  digits = 3
)

# Shuffling country reduces ROC-AUC by 0.20-0.28 in all models.
# In Random Forest, shuffling years_since_init_marketing_auth reduces
# ROC-AUC by 0.011 (Baseline + 1 EF); each other engineered feature
# by less than 0.004.

# ============================================================
# 6. VISUALIZATION
# ============================================================

feature_order <- shap_features[
  feature_set == "Baseline_plus_all_EF"
][order(mean_abs_SHAP), feature]

plot_shap <- copy(shap_features)
plot_shap[, scenario := factor(scenario_labels[feature_set], levels = scenario_labels)]
plot_shap[, feature := factor(feature, levels = feature_order)]

p_shap <- ggplot(plot_shap, aes(x = feature, y = mean_abs_SHAP, fill = scenario)) +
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

print(p_shap)

plot_perm <- copy(permutation_importance)
plot_perm[, scenario := factor(scenario_labels[feature_set], levels = scenario_labels)]
plot_perm[, feature := factor(feature, levels = feature_order)]
plot_perm[, model := factor(gsub("_", " ", model), levels = c("Ridge", "Random Forest", "XGBoost"))]

p_perm <- ggplot(plot_perm, aes(x = feature, y = mean_AUC_decrease, fill = scenario)) +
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

print(p_perm)

# SHAP summary (beeswarm-style) for the 15 most influential encoded
# columns: each point is one test report. Colour is 0/1 for indicator
# columns and the within-column rank (0-1) for numeric columns.

summary_data <- rbindlist(lapply(c("Baseline", "Baseline_plus_init_auth"), function(scenario) {

  res <- shap_results[[scenario]]
  top <- shap_columns[feature_set == scenario][order(-mean_abs_SHAP)][1:15, column]

  rbindlist(lapply(top, function(col) {
    v <- res$x_test[, col]
    data.table(
      scenario = scenario_labels[[scenario]],
      column = col,
      SHAP = res$shap[, col],
      value = if (all(v %in% c(0, 1))) v else (rank(v) - 1) / (length(v) - 1),
      importance = mean(abs(res$shap[, col]))
    )
  }))
}))

summary_data[, scenario := factor(scenario, levels = scenario_labels[1:2])]
summary_data[, column_label := reorder(paste(column, scenario, sep = "___"), importance)]

p_summary <- ggplot(summary_data, aes(x = SHAP, y = column_label, colour = value)) +
  geom_vline(xintercept = 0, linewidth = 0.3) +
  geom_jitter(width = 0, height = 0.2, size = 0.7, alpha = 0.6) +
  scale_y_discrete(labels = function(x) sub("___.*$", "", x)) +
  scale_colour_gradient(low = "#2c7bb6", high = "#d7191c", breaks = c(0, 1),
                        labels = c("low / absent", "high / present")) +
  facet_wrap(~ scenario, scales = "free_y") +
  labs(
    title = "XGBoost: SHAP values per test report",
    subtitle = "Positive values push towards Serious, negative towards NonSerious",
    x = "SHAP value (log-odds)",
    y = NULL,
    colour = "Feature value"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom")

print(p_summary)

# ============================================================
# 7. RESULTS EXPORT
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

saveRDS(
  list(
    feature_sets = feature_sets,
    models = model_names,
    n_permutations = n_permutations,
    seed = 2026
  ),
  file.path(output_dir, "interpretability_metadata.rds")
)

writeLines(
  capture.output(sessionInfo()),
  file.path(output_dir, "r_session_info.txt")
)
