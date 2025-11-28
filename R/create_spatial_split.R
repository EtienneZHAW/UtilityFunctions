#' Create a Spatially-Blocked Train/Test Split
#'
#' @description
#' This function takes a dataframe and creates spatial folds (clusters) using
#' k-means on the 'x' and 'y' columns. It then randomly samples a specified
#' number of these folds to be the test set, ensuring the train and test
#' sets are spatially separate and representative.
#'
#' @param df A dataframe that MUST contain columns named 'x' and 'y',
#'   which represent the spatial coordinates (e.g., pixel locations)
#'   for clustering.
#' @param n_folds The total number of spatial clusters (folds) to create.
#' @param folds_in_test The number of folds to randomly sample for the test set.
#' @param seed A random seed to make the k-means and sampling reproducible.
#'
#' @return A list with three elements:
#'   \item{train}{The training set dataframe (without the fold ID column).}
#'   \item{test}{The testing set dataframe (without the fold ID column).}
#'   \item{plot}{A ggplot object visualizing the train/test split.}
#'
#' @importFrom dplyr %>% select mutate pull filter slice_sample
#' @importFrom stats kmeans
#' @importFrom ggplot2 ggplot aes geom_point scale_color_manual labs theme_minimal guides
#'
#' @examples
#' \dontrun{
#' # Create dummy data
#' my_data <- data.frame(
#'   x = runif(1000),
#'   y = runif(1000),
#'   feature_1 = rnorm(1000)
#' )
#'
#' # Create a split with 20 total folds, 5 of which are for testing
#' splits <- create_spatial_split(my_data, n_folds = 20, folds_in_test = 5)
#'
#' # Access the components
#' train_df <- splits$train
#' test_df <- splits$test
#' print(splits$plot)
#' }
#'
#' @export
create_spatial_split <- function(df, n_folds = 20, folds_in_test = 5, seed = 123) {

  # Set seed for reproducible k-means
  set.seed(seed)

  # 1. Perform k-means clustering
  df %>%
    select(x, y) %>%
    kmeans(centers = n_folds) -> clustering_results

  # 2. Add fold IDs to the dataframe
  df %>%
    mutate(
      fold_id_test_train = clustering_results$cluster,
      fold_id_test_train = as.factor(fold_id_test_train)
    ) -> df_with_folds


  # --- 3. Select which folds will be in the test set ---

  # Get all unique fold IDs
  all_fold_ids <- df_with_folds %>%
    pull(fold_id_test_train) %>%
    unique()

  # Set seed again to make the *sampling of folds* reproducible
  set.seed(seed)

  # RANDOMLY sample 'n_test_folds' from the list of all IDs
  fold_ids_test_set <- sample(all_fold_ids, size = folds_in_test)


  # --- 4. Create the internal plot ---

  plot_title <- paste0("Spatial Train/Test Split (", folds_in_test, " of ", n_folds, " folds in test set)")

  sample_n <- ifelse(nrow(df_with_folds) > 1000, 1000, nrow(df_with_folds))

  spatial_split_plot <- df_with_folds %>%
    mutate(split_group = ifelse(fold_id_test_train %in% fold_ids_test_set, "Test", "Train")) %>%
    slice_sample(n = sample_n) %>%
    select(x, y, split_group) %>%

    ggplot(aes(x, y, color = split_group)) +
    geom_point(alpha = 0.8, size = 0.7) +
    scale_color_manual(values = c("Train" = "deepskyblue3", "Test" = "firebrick2")) +

    labs(
      title = plot_title,
      x = "X Coordinate",
      y = "Y Coordinate",
      color = "Split Group"
    ) +
    theme_minimal() +
    guides(alpha = "none")



  # --- 5. Create the test set ---
  df_with_folds %>%
    filter(fold_id_test_train %in% fold_ids_test_set) %>%
    select(!fold_id_test_train) -> test_set

  # --- 6. Create the training set ---
  df_with_folds %>%
    filter(!(fold_id_test_train %in% fold_ids_test_set)) %>%
    select(!fold_id_test_train) -> train_set

  rm(df_with_folds)
  gc()

  # --- 7. Return all three as a named list ---
  return(list(
    train = train_set,
    test = test_set,
    plot = spatial_split_plot
  ))
}




