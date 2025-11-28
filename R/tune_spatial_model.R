
#' Run Bayesian Hyperparameter Tuning with Spatial Folds
#'
#' @description
#' This function automates the `tune_bayes` process using spatial cross-validation.
#' It first creates spatial folds (clusters) using k-means on 'x' and 'y'
#' columns. It then runs `tune_bayes` with the provided model spec and
#' parameter set.
#'
#' @param df The training dataframe. Must contain 'x' and 'y' (spatial
#'   coordinates), 'target' (the outcome), and all predictor columns.
#' @param model_spec A `tidymodels` model specification with tunable
#'   parameters (e.g., from `boost_tree(mtry = tune())`).
#' @param param_set A `dials` parameter set object created with
#'   `dials::parameters()`.
#' @param n_folds The number of spatial k-means folds to create for the CV.
#' @param initial The number of initial random iterations for `tune_bayes`.
#' @param iter The number of Bayesian optimization iterations for `tune_bayes`.
#' @param control_no_improve The number of iterations `tune_bayes` will
#'   run without improvement before stopping.
#' @param seed A random seed for reproducible k-means and tuning.
#'
#' @return A `tune_results` tibble from `tune_bayes`.
#'
#' @importFrom dplyr %>% select mutate
#' @importFrom rsample group_vfold_cv
#' @importFrom recipes recipe step_rm step_range all_numeric_predictors
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom yardstick metric_set roc_auc
#' @importFrom tune tune_bayes control_bayes
#' @importFrom rlang .data
#'
#' @examples
#' \dontrun{
#' # Assuming 'df_train' is your training data.
#'
#' # 1. Define tunable model
#' xgb_spec_tune <- boost_tree(
#'     trees = tune(),
#'     mtry = tune(),
#'     learn_rate = tune()
#'   ) %>%
#'   set_engine("xgboost") %>%
#'   set_mode("classification")
#'
#' # 2. Define parameter search space
#' param_set <- dials::parameters(
#'     dials::mtry(range = c(3, 7)),
#'     dials::learn_rate(range = c(-10, -1), trans = log10_trans()),
#'     dials::trees(range = c(50, 150))
#' )
#'
#' # 3. Run the tuning function
#' tuning_results <- tune_spatial_model(
#'     df = df_train,
#'     model_spec = xgb_spec_tune,
#'     param_set = param_set,
#'     n_folds = 10,
#'     initial = 5,
#'     iter = 10
#' )
#'
#' # 4. Get best results
#' show_best(tuning_results, "roc_auc")
#' }
#'
#' @export
tune_spatial_model <- function(df, model_spec, param_set, n_folds = 10,
                               initial = 5, iter = 10, control_no_improve = 10,
                               seed = 123) {

  # --- 1. Create Spatial Folds ---
  set.seed(seed)

  df %>%
    select(.data$x, .data$y) %>%
    scale() -> scaled_coords

  scaled_coords %>%
    kmeans(centers = n_folds) -> clusters

  df %>%
    mutate(
      fold_id = clusters$cluster,
      fold_id = as.factor(.data$fold_id)
    ) -> df_id

  group_vfold_cv(df_id, group = .data$fold_id) -> spatial_folds


  # --- 2. Define the Recipe (as requested) ---
  model_rec <- recipe(target ~ ., data = df_id) %>%
    step_rm(.data$x, .data$y, .data$fold_id) %>%
    step_range(
      all_numeric_predictors(),
      min = 0,
      max = 1
    )


  # --- 3. Create the Workflow ---
  xgb_workflow <- workflow() %>%
    add_model(model_spec) %>%
    add_recipe(model_rec)


  # --- 4. Run Bayesian Optimization ---
  set.seed(seed) # Set seed again for reproducible tuning

  tune_results <- tune_bayes(
    xgb_workflow,
    resamples = spatial_folds,
    param_info = param_set,
    initial = initial,
    iter = iter,
    metrics = metric_set(roc_auc),
    control = control_bayes(
      verbose = TRUE,
      no_improve = control_no_improve
    )
  )


  # --- 5. Return the results ---
  return(tune_results)
}
