# ============================================================
# MODEL INTERPRETABILITY
# ============================================================
# Requires the updated 07_test_set_evaluation.R outputs.
# No model fitting, tuning, or changes to the held-out split.

library(data.table)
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
# 4. SAVE METADATA AND INSPECT RESULTS
# ============================================================

saveRDS(list(feature_set = scenario, features = artifact$features,
             hyperparameters = artifact$tune, test_ids = artifact$test_ids,
             positive_class = "Serious", shap_scale = "log-odds",
             max_prediction_difference = max(abs(prob - reference$prob_serious)),
             source_model = key),
        file.path(output_dir, "interpretability_metadata.rds"))
writeLines(capture.output(sessionInfo()), file.path(output_dir, "r_session_info.txt"))
print(head(shap_summary, 20))
message("Interpretability results saved to: ", normalizePath(output_dir))
