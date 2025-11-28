
#' Train on K-1 Spatial Folds and Predict on 1 Held-Out Fold
#'
#' @description
#' This is a helper function for `predict_dataset()`. It takes a full dataframe
#' containing spatial fold IDs, holds one fold out, trains a model on all
#' other folds, and returns the predictions for the held-out fold.
#'
#' @param full_data A dataframe that MUST contain 'x', 'y', 'target',
#'   predictors, and a 'fold_id' column.
#' @param fold_to_hold_out The specific ID (as a string or factor) of the
#'   fold to hold out for prediction.
#' @param model_spec The finalized, tuned `tidymodels` model specification
#'   to be fitted.
#'
#' @return A tibble (dataframe) containing the data for the `hold_out_fold`
#'   plus new prediction columns (e.g., `.pred_class`, `.pred_1`).
#'
#' @importFrom dplyr %>% filter
#' @importFrom rlang !! .data
#' @importFrom recipes recipe step_rm step_range all_numeric_predictors
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom parsnip fit
#' @importFrom generics augment
#'
#'
#' @export
train_and_predict_fold <- function(full_data, fold_to_hold_out, model_spec) {

  # 1. Split the data based on the fold ID
  # We use '!!' (bang-bang) to inject the 'fold_to_hold_out' variable
  hold_out_fold <- full_data %>%
    filter(.data$fold_id == !!fold_to_hold_out)

  train_folds <- full_data %>%
    filter(.data$fold_id != !!fold_to_hold_out)

  # 2. Define the recipe
  # This recipe is trained *only* on the 'train_folds' data.
  model_rec <- recipe(target ~ ., data = train_folds) %>%
    step_rm(.data$fold_id, .data$x, .data$y) %>% # Remove metadata
    step_range(
      all_numeric_predictors(),
      min = 0,
      max = 1
    )

  # 3. Define the workflow
  model_workflow <- workflow() %>%
    add_model(model_spec) %>%
    add_recipe(model_rec)

  # 4. Fit the model
  trained_model <- model_workflow %>%
    fit(data = train_folds)

  # 5. Predict on the held-out fold
  hold_out_fold_with_prediction <- trained_model %>%
    augment(new_data = hold_out_fold)

  # 6. Return the predicted data frame
  return(hold_out_fold_with_prediction)
}
