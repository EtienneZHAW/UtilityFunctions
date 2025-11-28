

#' Create a Full Spatial Cross-Prediction Raster
#'
#' @description
#' This function generates a complete set of out-of-sample predictions for an
#' entire dataset. It first creates 'k' spatial folds. It then iterates
#' (maps) through each fold, training a model on all *other* folds and
#' generating predictions for the single held-out fold.
#'
#' Finally, it stitches all the out-of-sample predictions together into a
#' single `terra` SpatRaster.
#'
#' @param df The full dataframe to predict. Must contain 'x', 'y' (spatial
#'   coordinates), 'target' (the outcome), and all predictor columns.
#' @param n_fold The number of spatial k-means folds to create.
#' @param model_spec The finalized, tuned `tidymodels` model specification
#'   that will be trained k-times.
#' @param seed A random seed for reproducible k-means clustering.
#'
#' @return A `SpatRaster` object from the `terra` package. The raster layers
#'   will include the predicted class (`.pred_class`), the true class
#'   (`target`), the class probability (`.pred_1`), and a binary column
#'   for correct predictions (`prediction_certainty`).
#'
#' @note This function requires the helper function `train_and_predict_fold()`
#'   to be available, as it calls it `n_fold` times.
#'
#' @importFrom dplyr %>% select mutate pull bind_rows
#' @importFrom stats kmeans
#' @importFrom purrr map
#' @importFrom terra rast
#' @importFrom rlang .data
#'
#' @examples
#' \dontrun{
#' # Assuming 'df' is your complete dataset
#' # and 'final_spec' is your finalized, tuned model.
#'
#' # This will run the full k-fold prediction process
#' final_prediction_raster <- predict_dataset(
#'   df = df,
#'   n_fold = 10,
#'   model_spec = final_spec
#' )
#'
#' # You can then plot the raster
#' # terra::plot(final_prediction_raster, "prediction_certainty")
#' }
#'
#' @export
predict_dataset <- function(df, n_fold, model_spec, seed = 123) {

  # Set seed for reproducible k-means
  set.seed(seed)

  # 1. Perform k-means clustering
  df %>%
    select(.data$x, .data$y) %>%
    kmeans(centers = n_fold) -> clustering_results

  # 2. Add fold IDs to the dataframe
  df %>%
    mutate(
      fold_id = clustering_results$cluster,
      fold_id = as.factor(.data$fold_id)
    ) -> df_with_folds

  df_with_folds %>%
    pull(.data$fold_id) %>%
    unique() -> fold_ids

  # 3. Map over the folds using the helper function
  predictions <- map(
    fold_ids,
    ~train_and_predict_fold(
      full_data = df_with_folds, # <-- Use df_with_folds
      fold_to_hold_out = .x,
      model_spec = model_spec     # <-- Use model_spec
    )
  )

  # 4. Stitch predictions together and create raster
  predictions %>%
    bind_rows() %>%
    mutate(
      prediction_certainty = ifelse(.data$.pred_class == .data$target, 1, 0)
    ) %>%
    # Select columns for the final raster
    select(
      .data$x,
      .data$y,
      .data$.pred_class,
      .data$target,
      .data$.pred_1, # Assumes positive class is "1"
      .data$prediction_certainty
    ) -> final_df

  return(final_df)
}
