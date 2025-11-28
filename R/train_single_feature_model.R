#' Train a Single-Feature Model with Spatial Cross-Validation
#'
#' @description
#' This function assesses the predictive power of a *single feature* using
#' spatial cross-validation. It first creates 'k' spatial folds using k-means
#' on the coordinates, then runs a full spatial CV using `fit_resamples`.
#'
#' It's designed for screening many features one by one.
#'
#' @param df A dataframe that MUST contain columns named 'x', 'y'
#'   (spatial coordinates), and 'target' (the outcome variable).
#' @param model A `tidymodels` model specification (e.g., from `boost_tree()`).
#' @param feature_name A string (character) with the exact name of the single
#'   predictor column to test.
#' @param n_folds The number of spatial k-means folds to create for the CV.
#' @param seed A random seed to make the k-means clustering reproducible.
#'
#' @return A list with two elements:
#'   \item{metrics}{A tibble (dataframe) of the performance metrics
#'     (accuracy, f_meas, roc_auc) for that single feature.}
#'   \item{plot}{A ggplot object visualizing the k-means spatial folds.}
#'
#' @importFrom dplyr %>% select mutate slice_sample all_of across
#' @importFrom stats kmeans
#' @importFrom ggplot2 ggplot aes geom_point guides labs theme_minimal
#' @importFrom rlang .data
#' @importFrom recipes recipe step_rm step_range step_mutate all_numeric_predictors
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom rsample group_vfold_cv
#' @importFrom yardstick metric_set accuracy f_meas roc_auc
#' @importFrom tune fit_resamples control_resamples collect_metrics
#'
#' @examples
#' \dontrun{
#' # Assuming 'df_train' is your training data, 'xgb_spec' is a model,
#' # and 'feature_names' is a vector of column names.
#'
#' # Run the function for the first feature
#' first_feature_results <- train_single_feature_model(
#'   df = df_train,
#'   model = xgb_spec,
#'   feature_name = feature_names[1],
#'   n_folds = 10
#' )
#'
#' # You can then map this over all features
#' all_feature_results <- purrr::map(
#'   feature_names,
#'   ~ train_single_feature_model(df_train, xgb_spec, .x, n_folds = 10)
#' )
#'
#' # Access results for the first feature
#' print(first_feature_results$metrics)
#' print(first_feature_results$plot)
#' }
#'
#' @export
train_single_feature_model <- function(df, model, feature_name, n_folds = 10, seed = 123) {

  set.seed(seed)

  # --- 1. Create spatial folds ---
  df  %>%
    select(.data$x, .data$y) %>%
    kmeans(centers = n_folds) -> clusters

  df %>%
    mutate(
      fold_id = clusters$cluster,
      fold_id = as.factor(.data$fold_id)
    ) -> df_with_folds


  # --- 2. Create the internal plot ---
  plot_title <- paste0("The ", n_folds, " clusters/folds created by k-means")

  sample_n <- ifelse(nrow(df_with_folds) > 1000, 1000, nrow(df_with_folds))

  spatial_fold_plot <- df_with_folds %>%
    slice_sample(n = sample_n) %>% # Sample for a fast plot
    select(.data$x, .data$y, .data$fold_id) %>%
    ggplot(aes(.data$x, .data$y, color = .data$fold_id)) +
    geom_point(alpha = 0.8, size = 0.7) +
    guides(color = "none") + # Hide the legend (it's too busy)
    labs(
      title = plot_title,
      x = "X Coordinate",
      y = "Y Coordinate"
    ) +
    theme_minimal()


  # --- 3. Prepare data for modeling ---
  df_with_folds %>%
    select(
      all_of(feature_name),
      .data$target,
      .data$fold_id,
      .data$x, .data$y
    ) -> single_feature_df


  rm(df_with_folds)
  gc()

  # --- 4. Define tidymodels objects ---
  single_feature_rec <- recipe(target ~ ., data = single_feature_df) %>%
    step_rm(.data$x, .data$y, .data$fold_id) %>%
    step_range(
      all_numeric_predictors(),
      min = 0,
      max = 1
    ) %>%
    # Workaround for XGBoost crash (Input pointer misalignment)
    step_mutate(across(all_numeric_predictors(), ~ .x + 0))

  single_feature_workflow <- workflow() %>%
    add_model(model) %>%
    add_recipe(single_feature_rec)

  group_vfold_cv(single_feature_df, group = .data$fold_id) -> single_features_spatial_folds

  my_metrics <- metric_set(accuracy, f_meas, roc_auc)

  # --- 5. Run spatial cross-validation ---
  spatial_fit_results <- fit_resamples(
    single_feature_workflow,
    resamples = single_features_spatial_folds,
    metrics = my_metrics,
    control = control_resamples(
      verbose = TRUE,
      save_pred = TRUE
    )
  )

  final_metrics <- collect_metrics(spatial_fit_results)

  results_df <- final_metrics %>%
    mutate(feature = feature_name)

  rm(single_features_spatial_folds)
  rm(single_feature_df)
  gc()

  cat("Finished iterations with Feature:", feature_name, "\n")

  # --- 6. Return a named list ---
  return(list(
    metrics = results_df,
    plot = spatial_fold_plot
  ))
}