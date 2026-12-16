# Participants to run through gaitquality, chosen as the DLGI paper
# (Brand et al. 2026, medRxiv 2026.12.07.26369816; code in
# yonbrand/daily-living-gait-aging, dlgait/cohorts/nhanes_build/cohort.py):
#   NHANES 2011-2012 (G) and 2013-2014 (H), RIDAGEYR >= 20 (11,329)
#   -> PAXSTS == 1 in PAXHD, i.e. raw 80 Hz data released (9,504).
# Everyone in this list is processed. The later filters (>= 3 valid wear
# days, complete sex and education, ages 20-79) are applied in
# 06_output_gaitquality_dlgi.R, after processing.
library(dplyr)
source(here::here("code", "R", "helper_functions.R"))
source(here::here("code", "R", "utils.R"))

# the first of the candidate folders holding the file (the layout differs
# between machines: data/demographics on the laptop, data/demographics/raw
# on JHPCE)
find_xpt = function(file, dirs) {
  paths = file.path(dirs, file)
  hit = paths[file.exists(paths)]
  if (length(hit) == 0) {
    stop(file, " not found in: ", paste(dirs, collapse = ", "))
  }
  hit[1]
}

read_both = function(fmt, dirs, cols = NULL) {
  dplyr::bind_rows(lapply(c(G = "G", H = "H"), function(s) {
    x = haven::read_xpt(find_xpt(sprintf(fmt, s), dirs))
    x = haven::zap_labels(x)
    if (!is.null(cols)) x = x[, cols]
    x$version = paste0("pax_", tolower(s))
    x
  }))
}

demo = read_both("DEMO_%s.XPT",
                 here::here("data", "demographics", c("", "raw")),
                 c("SEQN", "RIDAGEYR", "RIAGENDR", "DMDEDUC2"))
paxhd = read_both("PAXHD_%s.XPT",
                  here::here("data", c("raw", "demographics/raw")),
                  c("SEQN", "PAXSTS"))

cohort = demo %>%
  filter(RIDAGEYR >= 20) %>%
  inner_join(paxhd, by = c("SEQN", "version")) %>%
  filter(PAXSTS == 1) %>%
  transmute(
    id = as.character(SEQN),
    version,
    age = RIDAGEYR,                       # top-coded at 80
    msex = case_when(RIAGENDR == 1 ~ 1, RIAGENDR == 2 ~ 0),
    # as the paper: DMDEDUC2 -> approximate years; refused/don't know -> NA
    educ = c(`1` = 6, `2` = 10, `3` = 12, `4` = 14, `5` = 16)[
      as.character(DMDEDUC2)]
  )
stopifnot(nrow(cohort) == 9504, !anyDuplicated(cohort$id))

files = readRDS(here::here("data", "raw", "all_filenames.rds")) %>%
  select(id, version, fold) %>%
  mutate(id = as.character(id))
zero = readr::read_csv(here::here("data", "raw", "all_zero.csv.gz"),
                       show_col_types = FALSE) %>%
  transmute(id = as.character(id), version, all_zero)

cohort = cohort %>%
  left_join(files, by = c("id", "version")) %>%
  left_join(zero, by = c("id", "version")) %>%
  mutate(
    all_zero = coalesce(all_zero, FALSE),
    # paths are rebuilt here so the list works on any machine
    csv_file = here::here("data", "csv", version, paste0(id, ".csv.gz")),
    gaitquality_file = here::here("data", "gaitquality", version,
                                  paste0(id, ".rds"))
  )
stopifnot(!anyNA(cohort$fold))

outfile = here::here("data", "gaitquality", "cohort.csv.gz")
dir.create(dirname(outfile), showWarnings = FALSE, recursive = TRUE)
readr::write_csv(cohort, outfile)
cat("cohort:", nrow(cohort), "participants;",
    sum(cohort$all_zero), "with all-zero data;",
    sum(!file.exists(cohort$csv_file)), "CSV files missing\n")
