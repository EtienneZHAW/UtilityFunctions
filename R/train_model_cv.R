

#' Train a Full Model with Spatial Cross-Validation
#'
#' @description
#' This function trains a full model (using all predictors) on a
#' spatially-aware cross-validation. It first creates 'k' spatial folds
#' using k-means on the 'x' and 'y' coordinates, then runs
#' `fit_resamples` on the provided model specification.
#'
#' @param df A dataframe that MUST contain 'x' and 'y' (spatial coordinates),
#'   'target' (the outcome), and all predictor columns.
#' @param model A `tidymodels` model specification (e.g., from `boost_tree()`).
#' @param n_folds The number of spatial k-means folds to create for the CV.
#' @param seed A random seed for reproducible k-means clustering.
#'
#' @return A tibble (dataframe) of the collected performance metrics
#'   (.metric, .mean, .std_err, etc.) for the full model.
#'
#' @importFrom dplyr %>% select mutate
#' @importFrom rsample group_vfold_cv
#' @importFrom recipes recipe step_rm step_range all_numeric_predictors
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom yardstick metric_set accuracy f_meas roc_auc
#' @importFrom tune fit_resamples control_resamples collect_metrics
#' @importFrom rlang .data
#'
#' @examples
#' \dontrun{
#' # Assuming 'df_train' is your training data with selected features
#' # and 'xgb_spec' is your basic (non-tuned) model specification.
#'
#' baseline_results <- train_model_cv(
#'   df = df_train,
#'   model = xgb_spec,
#'   n_folds = 10
#' )
#'
#' print(baseline_results)
#' }
#'
#' @export
train_model_cv <- function(df, model, n_folds, seed = 123) {

  # Use the 'seed' argument, not a hardcoded value
  set.seed(seed)

  # 1. Scale coordinates for better clustering
  df %>%
    select(.data$x, .data$y) %>%
    scale() -> scaled_coords

  # 2. Run a more robust k-means
  scaled_coords %>%
    kmeans(
      centers = n_folds
    ) -> clusters

  df %>%
    mutate(
      fold_id = clusters$cluster,
      fold_id = as.factor(.data$fold_id)
    ) -> df_id

  group_vfold_cv(df_id, group = .data$fold_id) -> spatial_folds

  # 3. Define the recipe
  model_rec <- recipe(target ~ ., data = df_id) %>%
    step_rm(.data$x, .data$y, .data$fold_id) %>%
    step_range(
      all_numeric_predictors(),
      min = 0,
      max = 1
    )

  # 4. Define the workflow
  model_workflow <- workflow() %>%
    add_model(model) %>%
    add_recipe(model_rec)

  # 5. Define metrics
  my_metrics <- metric_set(accuracy, f_meas, roc_auc)

  # 6. Fit the resamples
  spatial_fit_results <- fit_resamples(
    model_workflow,
    resamples = spatial_folds,
    metrics = my_metrics,
    control = control_resamples(
      verbose = TRUE,
      save_pred = TRUE
    )
  )

  # 7. Collect and return the final metrics
  final_metrics <- collect_metrics(spatial_fit_results)

  rm(df_id) # Clean up intermediate data

  return(final_metrics)
}
