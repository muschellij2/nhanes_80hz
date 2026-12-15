library(callr)
library(dplyr)
library(tidyr)
library(janitor)
library(activerse)
reticulate::use_condaenv("actinet")
source(here::here("code", "R", "helper_functions.R"))
source(here::here("code", "R", "utils.R"))
library(actinet)


stepcount_callr = function(data,
                           ...) {
  args = list(data, ...)

  if (nzchar(Sys.which("nvidia-smi"))) {
    reticulate::use_condaenv("ukbb_stepcount_gpu")
    args$pytorch_device = "cuda:0"
  } else {
    reticulate::use_condaenv("ukbb_stepcount")
  }
  print(stepcount::stepcount_check())

  res = do.call(actimetrics::acti_calculate_stepcount, args = args)
  return(res)
}


forest_callr = function(data,
                        ...) {
  reticulate::use_condaenv("ukbb_forest")
  fr = reticulate::import("forest")
  oak = fr$oak$base
  print(oak)
  res = actimetrics::acti_calculate_forest(data, ...)
  return(res)
}

fold = NULL
rm(list = c("fold"))

builtins <- reticulate::import_builtins()
js = reticulate::import("json")

df = readRDS(here::here("data", "raw", "all_filenames.rds"))
xdf = df

ifold = get_fold()

if (!all(is.na(ifold))) {
  df = df %>%
    filter(fold %in% ifold)
}
iid = 1
calibrate = FALSE
run_stepcount = TRUE
run_forest = TRUE

# df = df %>%
#   filter(!file.exists(file_minute))
for (iid in seq(nrow(df))) {
  print(iid)
  idf = df[iid,]
  print(idf)
  idf$file = idf$csv_file
  # outfiles = c(idf$file_minute, idf$file_daily)
  if (!all(file.exists(outfiles)) || force) {
    system.time({
      data = readr::read_csv(idf$file, progress = TRUE, guess_max = Inf,
                             show_col_types = FALSE)
    })
    attr(data, "sample_rate") = 80L
    colnames(data) = c("time", "x", "y", "z")

    print(head(data))
    sample_rate = attr(data, "sample_rate")

    if (calibrate) {
      system.time({
        data <- acti_calibrate(data)
      })
    }

    message("Processing Data")
    # The reader already returns resampled data, so we can start processing.
    system.time({
      processed <- acti_process(data)
    })

    if (run_stepcount) {
      system.time({
        message("Running Stepcount")
        stepcount_file = stepcount::sc_write_csv(data)
      })

      # 2. Run the isolated background R process
      steps <- callr::r(
        func = stepcount_callr,
        show = TRUE,
        args = list(data = stepcount_file,
                    sample_rate = sample_rate,
                    model_type = "ssl",
                    model_path = here::here("stepcount_models/ssl-20230208.joblib.lzma")
        ) # Safely injects data into the process
      )


      # Step counts come from the Python-backed stepcount implementation.
      # steps <- acti_calculate_stepcount(stepcount_file)

      steps = steps %>%
        rename(steps_stepcount_ssl = steps)

      processed <- processed %>%
        dplyr::full_join(steps)

      steps <- callr::r(
        func = stepcount_callr,
        show = TRUE,
        args = list(data = stepcount_file,
                    sample_rate = sample_rate,
                    model_type = "rf",
                    model_path = here::here("stepcount_models/rf-20230713.joblib.lzma")
        ) # Safely injects data into the process
      )

      # steps <- acti_calculate_stepcount(stepcount_file, model_type = "rf")
      steps = steps %>%
        rename(steps_stepcount_rf = steps) %>%
        select(-any_of("walking"))

      processed <- processed %>%
        dplyr::full_join(steps)
      file.remove(stepcount_file)
    }

    # Verisense steps
    message("Running vs")
    steps <- acti_calculate_verisense(data,
                                      resample_to_15hz = TRUE,
                                      method = "original") %>%
      rename(steps_vs_original = steps)
    processed <- processed %>%
      dplyr::full_join(steps)

    # Verisense steps Revised
    message("Running vs revised")
    steps <- acti_calculate_verisense(data,
                                      resample_to_15hz = TRUE,
                                      method = "revised") %>%
      rename(steps_vs_revised = steps)
    processed <- processed %>%
      dplyr::full_join(steps)

    message("Running sdt")
    steps <- acti_calculate_sdt(data) %>%
      rename(steps_sdt = steps)
    processed <- processed %>%
      dplyr::full_join(steps)


    if (run_forest) {
      message("Running forest")
      # steps <- acti_calculate_forest(data)

      steps <- callr::r(
        func = forest_callr,
        show = TRUE,
        args = list(data = data) # Safely injects data into the process
      )

      steps = steps %>%
        rename(steps_forest = steps)
      processed <- processed %>%
        dplyr::full_join(steps)
    }


    rm(data); gc()

    # Flag which days have enough valid wear time to count as included.
    inclusion <- create_day_inclusion(processed, min_required = 1368L)
    processed <- processed %>%
      mutate(date = as.Date(time)) %>%
      left_join(inclusion)

    readr::write_rds(processed, idf$file_minute)

    # A small helper for daily totals that ignore missing values.
    na_sum <- function(x) sum(x, na.rm = TRUE)

    # Collapse the minute-level data to daily totals for the measures we care about.
    daily <- processed %>%
      acti_create_date() %>%
      group_by(date) %>%
      summarise(
        dplyr::across(
          c(any_of(c("counts", "counts_log10", "MIMS", "mims")),
            starts_with("steps")
          ),
          na_sum
        )
      )

    daily <- daily %>%
      full_join(inclusion)
    readr::write_rds(processed, idf$file_daily)

    #
    # map_data <- daily %>%
    #   filter(is_included) %>%
    #   summarise(
    #     dplyr::across(starts_with("steps"), mean),
    #     ac = mean(counts)
    #   ) %>%
    #   pivot_longer(
    #     cols = c(starts_with("steps"), ac),
    #     names_to = "measure",
    #     values_to = "value"
    #   )
    #
    # map_data
    #
    # actiquantiles::acti_map_nhanes(map_data)
    # actiquantiles::acti_map_nhanes(map_data, age = NULL, sex = NULL)
  }
}


