# Combine the gaitquality results and score the DLGI as the paper's NHANES
# analyses (yonbrand/daily-living-gait-aging, dlgait/cohorts/nhanes.py):
#   processed (wear-time validation passed: >= 72 h of wear, data in all
#     24 hours of the day; then the first and last days dropped)
#   -> >= 3 valid wear days (full days left after trimming)     paper: 8,082
#   -> complete covariates: sex and education (DMDEDUC2 1-5)    paper: 8,075
#      = the analytic sample. Facet scores are refit on it, signs aligned
#      to the MAP loadings by Tucker's congruence, and the DLGI uses the
#      paper's frozen NHANES weights (fit on these 8,075).
#   -> ages 20-79 for the lifespan analyses (age is top-coded
#      at 80)                                                    paper: 7,540
#   -> every facet scored                                        paper: 7,502
# The mortality analyses use the analytic sample aged 50 and over (80+ kept).
library(dplyr)
# PyTorch 2.11+ wheels on PyPI use CUDA 13, which has no kernels for Volta
# (compute capability 7.0: JHPCE's Titan V, V100 and V100S). torch 2.10 uses
# CUDA 12.8 and runs on every JHPCE GPU type. Set before library(gaitquality),
# the same in every script, so they all share one Python environment.
options(gaitquality.torch = "torch==2.10.*")
library(gaitquality)
`%||%` = function(a, b) if (is.null(a)) b else a
source(here::here("code", "R", "gaitquality_provenance.R"))

cohort = readr::read_csv(here::here("data", "gaitquality", "cohort.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
# Only the small summaries are read (info, features, provenance), not the
# full results; 05_check_gaitquality.R checks they match the full results.
cohort$summary_file = summary_file(cohort$gaitquality_file)
have = file.exists(cohort$summary_file)
cat(sum(have), "of", nrow(cohort), "participants have results\n")

res = lapply(cohort$summary_file[have], readRDS)
names(res) = cohort$id[have]

# every result must come from the same versions, weights and settings
keys = vapply(res, function(x) x$provenance$key_hash, character(1))
if (length(unique(keys)) > 1 &&
    !identical(Sys.getenv("GQ_ALLOW_MIXED"), "1")) {
  print(table(key = keys))
  stop("results were made under ", length(unique(keys)), " different ",
       "provenance keys; rerun them or set GQ_ALLOW_MIXED=1")
}

info = bind_rows(lapply(names(res), function(id) {
  x = res[[id]]$info
  p = res[[id]]$provenance
  tibble(id = id,
         processed = isTRUE(x$Processed),
         wear_validation = as.character(x$WearValidation %||% NA),
         wear_hours = as.numeric(x$WearHours %||% NA),
         calib_ok = as.integer(x$CalibOK %||% NA),
         sample_rate = as.numeric(x$SampleRate %||% NA),
         minutes = as.numeric(x$ElapsedMinutes %||% NA),
         key_hash = p$key_hash,
         gaitquality_version = p$key$gaitquality,
         torch_version = p$key$torch,
         device = p$device,
         run_time = p$time)
}))
readr::write_csv(info, here::here("data", "gaitquality", "processing_info.csv.gz"))

# as gq_features(), from the summaries' features
feat = bind_rows(lapply(info$id[info$processed], function(id) {
  f = res[[id]]$features
  if (is.null(f)) return(NULL)
  cbind(data.frame(id = id, stringsAsFactors = FALSE), f)
}))
feat = cohort %>%
  select(id, version, age, msex, educ) %>%
  inner_join(feat, by = "id")
readr::write_csv(feat, here::here("data", "gaitquality", "features.csv.gz"))

analytic = feat %>%
  filter(wear_days >= 3, !is.na(msex), !is.na(educ))
lifespan = analytic %>% filter(age <= 79)

cat("processed (wear-time validation passed):", nrow(feat), "\n",
    ">= 3 wear days:", sum(feat$wear_days >= 3), "\n",
    "analytic (complete sex and education):", nrow(analytic), "\n",
    "ages 20-79:", nrow(lifespan), "\n")

# Paper scores: fit on the analytic sample (ages 20+)
scores = gq_dlgi(analytic, id = "id", weights = "nhanes")
scores = analytic %>%
  select(id, version, age, msex, educ, wear_days) %>%
  inner_join(scores, by = "id")
facets = c("F1_gait_quantity", "F2_gait_bout_characteristics",
           "F3_within_bout_variability", "F4_bout_to_bout_variability",
           "F5_distribution_day_to_day")
scores$all_facets = stats::complete.cases(scores[, facets])
cat("ages 20-79 with every facet scored:",
    sum(scores$age <= 79 & scores$all_facets), "\n")
readr::write_csv(scores, here::here("data", "gaitquality", "dlgi_scores.csv.gz"))
