# Daily steps from gaitquality (ElderNet, dlgi settings) and stepcount (RF
# and, where it was run, SSL) on the same NHANES participant-days.
#
# Run as an array over the folds (fold from SLURM_ARRAY_TASK_ID, as 05), then
# 08b_steps_agreement.R. Writes, per fold,
#   data/gaitquality/steps_compare/fold_<k>.csv.gz   one row per participant-day
#   data/gaitquality/steps_compare/fold_<k>_offsets.csv.gz   clock check
# and skips a fold whose output exists (GQ_FORCE=1 redoes it).
#
# Days: the days gaitquality analysed (its daily table: whole days after the
# first and last are trimmed). Per day:
#   gq_steps        sum of gaitquality's bout total_steps (bouts >= 10 s; a
#                   bout is assigned to the day it starts on, as gq_aggregate)
#   gq_walk_min     minutes in gaitquality bouts
#   gq_n_bouts
#   <m>_steps       stepcount steps on that date (all windows; NA = non-wear)
#   <m>_walk_min    minutes of stepcount windows called walking
#   <m>_wear_h      hours of stepcount windows that are not non-wear
#   <m>_cover_h     hours of the date the stepcount series covers (24 = all)
# and, to split the gap between the two into detection and counting:
#   <m>_steps_in_gq     stepcount steps in windows whose midpoint falls inside
#                       a gaitquality bout (the same time, counted by each)
#   <m>_walk_min_in_gq  minutes of those windows that stepcount calls walking
#   <m>_steps_run1, <m>_steps_run2_5, <m>_steps_run6p
#                       stepcount steps in its runs of consecutive walking
#                       windows of 1 (10 s), 2-5 (20-50 s) and >= 6 (>= 1 min)
#   <m>_steps_nonwalk   stepcount steps in windows it does not call walking
# Clocks: stepcount's times went through R's POSIXct and were written as UTC,
# so they may be shifted by the time zone of the session that ran it. The
# shift is measured per participant (stepcount's first window vs the CSV's
# first HEADER_TIMESTAMP, rounded to whole hours), reported, and removed, so
# both are on the recording's own clock before dates are matched.
library(dplyr)
source(here::here("code", "R", "helper_functions.R"))
source(here::here("code", "R", "utils.R"))

cohort = readr::read_csv(here::here("data", "gaitquality", "cohort.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
files = readRDS(here::here("data", "raw", "all_filenames.rds")) %>%
  mutate(id = as.character(id))
sc_cols = intersect(c(rf = "rf_stepcount_file", ssl = "stepcount_file"),
                    names(files))
names(sc_cols) = c(rf_stepcount_file = "rf", stepcount_file = "ssl")[sc_cols]
cohort = cohort %>%
  left_join(files %>% select(id, version, all_of(unname(sc_cols))),
            by = c("id", "version"))

ifold = get_fold()
if (!all(is.na(ifold))) cohort = cohort %>% filter(fold %in% ifold)
tag = if (all(is.na(ifold))) "all" else paste(ifold, collapse = "_")
outdir = here::here("data", "gaitquality", "steps_compare")
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
outfile = file.path(outdir, paste0("fold_", tag, ".csv.gz"))
if (file.exists(outfile) && !identical(Sys.getenv("GQ_FORCE"), "1")) {
  cat(outfile, "exists; GQ_FORCE=1 to redo\n")
  quit(save = "no")
}

csv_start = function(file) {
  x = readr::read_csv(file, n_max = 1, col_types = readr::cols(.default = "c"),
                      progress = FALSE)
  as.POSIXct(x$HEADER_TIMESTAMP[1], tz = "UTC",
             tryFormats = c("%Y-%m-%d %H:%M:%OS", "%Y-%m-%dT%H:%M:%OS"))
}

read_sc = function(file) {
  readr::read_csv(file, col_types = readr::cols(
    time = readr::col_datetime(format = ""), steps = readr::col_double(),
    walking = readr::col_logical(), non_wear = readr::col_logical()),
    progress = FALSE)
}

extra_cols = c("steps_in_gq", "walk_min_in_gq", "steps_run1", "steps_run2_5",
               "steps_run6p", "steps_nonwalk")
day_rows = list()
offsets = list()
for (i in seq_len(nrow(cohort))) {
  idf = cohort[i, ]
  if (!file.exists(idf$gaitquality_file)) next
  out = readRDS(idf$gaitquality_file)
  if (!isTRUE(out$info$Processed) || is.null(out$daily) ||
      nrow(out$daily) == 0) next
  tz = if (is.null(out$tz)) "UTC" else out$tz
  days = tibble(id = idf$id, version = idf$version, fold = idf$fold,
                date = as.Date(out$daily$date))
  b = out$bouts
  # bout intervals on the recording's wall clock, in seconds, as stepcount's
  # times are after the shift is removed
  bs = be = numeric(0)
  if (!is.null(b) && nrow(b) > 0) {
    bs = as.numeric(as.POSIXct(format(b$start_time, "%Y-%m-%d %H:%M:%OS",
                                      tz = tz), tz = "UTC"))
    be = bs + b$duration_sec
    o = order(bs); bs = bs[o]; be = be[o]
  }
  if (!is.null(b) && nrow(b) > 0) {
    bd = tibble(date = as.Date(format(b$start_time, "%Y-%m-%d", tz = tz)),
                steps = b$total_steps, dur = b$duration_sec) %>%
      group_by(date) %>%
      summarise(gq_steps = sum(steps), gq_walk_min = sum(dur) / 60,
                gq_n_bouts = n(), .groups = "drop")
  } else {
    bd = tibble(date = as.Date(character(0)), gq_steps = numeric(0),
                gq_walk_min = numeric(0), gq_n_bouts = integer(0))
  }
  days = days %>%
    left_join(bd, by = "date") %>%
    mutate(across(c(gq_steps, gq_walk_min, gq_n_bouts), ~ coalesce(.x, 0)))
  rm(out, b)

  t_csv = NULL
  for (m in names(sc_cols)) {
    f = idf[[sc_cols[[m]]]]
    days[[paste0(m, "_steps")]] = NA_real_
    days[[paste0(m, "_walk_min")]] = NA_real_
    days[[paste0(m, "_wear_h")]] = NA_real_
    days[[paste0(m, "_cover_h")]] = NA_real_
    for (v in extra_cols) days[[paste0(m, "_", v)]] = NA_real_
    if (is.na(f) || !file.exists(f)) next
    sc = try(read_sc(f), silent = TRUE)
    if (inherits(sc, "try-error") || nrow(sc) < 2) next
    if (is.null(t_csv)) t_csv = try(csv_start(idf$csv_file), silent = TRUE)
    shift_h = if (inherits(t_csv, "try-error") || is.na(t_csv)) NA_real_ else
      round(as.numeric(difftime(min(sc$time), t_csv, units = "hours")))
    offsets[[length(offsets) + 1]] = tibble(
      id = idf$id, model = m, shift_h = shift_h,
      raw_s = if (is.na(shift_h)) NA_real_ else
        as.numeric(difftime(min(sc$time), t_csv, units = "secs")))
    if (is.na(shift_h)) next
    win_s = as.numeric(stats::median(diff(as.numeric(sc$time))))
    mid = as.numeric(sc$time) - shift_h * 3600 + win_s / 2
    k = findInterval(mid, bs)
    in_gq = k > 0 & mid < be[pmax(k, 1)]
    w = sc$walking %in% TRUE
    r = rle(w)
    run = rep(r$lengths, r$lengths)
    sc = sc %>%
      mutate(date = as.Date(format(time - shift_h * 3600, "%Y-%m-%d",
                                   tz = "UTC")),
             s0 = coalesce(steps, 0), in_gq = in_gq, w = w, run = run) %>%
      group_by(date) %>%
      summarise(steps = if (all(non_wear | is.na(steps))) NA_real_ else
                  sum(steps, na.rm = TRUE),
                walk_min = sum(walking %in% TRUE) * win_s / 60,
                wear_h = sum(!(non_wear %in% TRUE)) * win_s / 3600,
                cover_h = n() * win_s / 3600,
                steps_in_gq = sum(s0[in_gq]),
                walk_min_in_gq = sum(w & in_gq) * win_s / 60,
                steps_run1 = sum(s0[w & run == 1]),
                steps_run2_5 = sum(s0[w & run >= 2 & run <= 5]),
                steps_run6p = sum(s0[w & run >= 6]),
                steps_nonwalk = sum(s0[!w]),
                .groups = "drop")
    j = match(days$date, sc$date)
    days[[paste0(m, "_steps")]] = sc$steps[j]
    days[[paste0(m, "_walk_min")]] = sc$walk_min[j]
    days[[paste0(m, "_wear_h")]] = sc$wear_h[j]
    days[[paste0(m, "_cover_h")]] = sc$cover_h[j]
    for (v in extra_cols) days[[paste0(m, "_", v)]] = sc[[v]][j]
  }
  day_rows[[length(day_rows) + 1]] = days
  if (i %% 25 == 0) cat(format(Sys.time()), i, "of", nrow(cohort), "\n")
}
res = bind_rows(day_rows)
off = bind_rows(offsets)
readr::write_csv(off, file.path(outdir, paste0("fold_", tag, "_offsets.csv.gz")))
readr::write_csv(res, outfile)
cat(nrow(res), "participant-days for", n_distinct(res$id), "participants\n")
if (nrow(off)) {
  cat("stepcount clock shift (hours) vs the CSV:\n")
  print(table(model = off$model, shift_h = off$shift_h, useNA = "ifany"))
}
