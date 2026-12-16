# Check the gaitquality outputs of 05_output_run_gaitquality.R before
# 06_output_gaitquality_dlgi.R combines them:
#   1. every full <id>.rds has a <id>.summary.rds and vice versa
#   2. each summary's recorded md5 and size match its full result
#   3. for a random sample (all with GQ_CHECK_N=all), the full result's info,
#      settings, features and provenance are identical to the summary's
#   4. every summary (and error file) has the same provenance key
# Also lists participants with errors and those not yet run.
# Writes data/gaitquality/check.csv.gz (one row per participant) and stops
# if any check fails.
library(dplyr)
source(here::here("code", "R", "gaitquality_provenance.R"))

cohort = readr::read_csv(here::here("data", "gaitquality", "cohort.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
cohort = cohort %>%
  mutate(summary_file = summary_file(gaitquality_file),
         error_file = error_file(gaitquality_file),
         has_full = file.exists(gaitquality_file),
         has_summary = file.exists(summary_file),
         has_error = file.exists(error_file))

problems = character(0)
fail = function(...) {
  msg = paste0(...)
  problems <<- c(problems, msg)
  message("FAIL: ", msg)
}

# 1. pairs
full_only = cohort %>% filter(has_full, !has_summary)
summary_only = cohort %>% filter(!has_full, has_summary)
if (nrow(full_only)) {
  fail(nrow(full_only), " full results without a summary (killed mid-write ",
       "or made before summaries existed; 05 reruns them): ",
       paste(head(full_only$id), collapse = ", "))
}
if (nrow(summary_only)) {
  fail(nrow(summary_only), " summaries without a full result: ",
       paste(head(summary_only$id), collapse = ", "))
}

# 2. md5 and size of the full results against the summaries
both = cohort %>% filter(has_full, has_summary)
cat("hashing", nrow(both), "full results\n")
summ = lapply(both$summary_file, readRDS)
names(summ) = both$id
both = both %>%
  mutate(
    full_md5 = unname(tools::md5sum(gaitquality_file)),
    full_size = file.size(gaitquality_file),
    summary_md5 = vapply(summ, function(x) x$full_md5 %||% NA_character_,
                         character(1)),
    summary_size = vapply(summ, function(x) as.numeric(x$full_size %||% NA),
                          numeric(1)),
    key_hash = vapply(summ, function(x) {
      x$provenance$key_hash %||% NA_character_
    }, character(1)),
    md5_ok = !is.na(summary_md5) & full_md5 == summary_md5 &
      full_size == summary_size
  )
if (any(!both$md5_ok)) {
  fail(sum(!both$md5_ok), " full results whose md5/size differ from their ",
       "summary: ", paste(head(both$id[!both$md5_ok]), collapse = ", "))
}

# 3. contents, for a sample
n_check = Sys.getenv("GQ_CHECK_N", "100")
n_check = if (n_check == "all") nrow(both) else min(as.integer(n_check),
                                                   nrow(both))
set.seed(20261215)
sample_ids = sample(both$id, n_check)
both$content_ok = NA
fields = c("info", "settings", "features", "provenance")
for (id in sample_ids) {
  i = which(both$id == id)
  full = readRDS(both$gaitquality_file[i])
  ok = all(vapply(fields, function(f) {
    identical(full[[f]], summ[[id]][[f]])
  }, logical(1)))
  both$content_ok[i] = ok
}
cat("compared contents of", n_check, "full results with their summaries\n")
if (any(both$content_ok %in% FALSE)) {
  fail(sum(both$content_ok %in% FALSE), " full results whose contents ",
       "differ from their summary: ",
       paste(head(both$id[both$content_ok %in% FALSE]), collapse = ", "))
}

# 4. one provenance key across all results and errors
errs = cohort %>% filter(has_error)
err_keys = vapply(errs$error_file, function(f) {
  readRDS(f)$provenance$key_hash %||% NA_character_
}, character(1), USE.NAMES = FALSE)
keys = c(both$key_hash, err_keys)
cat("provenance keys (results and errors):\n")
print(table(key = keys, useNA = "ifany"))
if (length(unique(keys)) > 1) {
  fail(length(unique(keys)), " different provenance keys: results were ",
       "made under different versions, weights or settings")
}
if (nrow(errs)) {
  cat(nrow(errs), "participants failed in gaitquality() (see their",
      ".error.txt):", paste(head(errs$id, 20), collapse = ", "), "\n")
}
not_run = cohort %>% filter(!has_summary, !has_error, !all_zero,
                            file.exists(csv_file))
cat(nrow(not_run), "participants with data not yet run\n")

out = cohort %>%
  select(id, version, fold, has_full, has_summary, has_error, all_zero) %>%
  left_join(both %>% select(id, key_hash, md5_ok, content_ok), by = "id")
readr::write_csv(out, here::here("data", "gaitquality", "check.csv.gz"))

if (length(problems)) {
  stop(length(problems), " check(s) failed:\n- ",
       paste(problems, collapse = "\n- "), call. = FALSE)
}
cat("all checks passed\n")
