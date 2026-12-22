# Agreement of gaitquality's and stepcount's daily steps in NHANES, from the
# per-fold output of 08_compare_steps.R, on the analytic sample of
# 06_output_gaitquality_dlgi.R (dlgi_scores.csv.gz).
#
# Valid day, per stepcount model: its wear >= GQ_MIN_WEAR_H hours (default
# 16) and steps recorded. Person: mean over valid days, with at least
# GQ_MIN_DAYS valid days (default 3). Per stepcount model, gaitquality vs it:
#   ratio of person means (gaitquality / stepcount), median and IQR
#   Spearman correlation, ICC(2,1) and Bland-Altman bias and limits
#   the same by age band and sex, and for walking minutes
# There is no reference here: this is agreement, not accuracy. On Mobilise-D
# TVS gaitquality counted about 10% fewer steps than INDIP, because it counts
# only bouts of 10 s or more; expect a similar or larger shortfall here, most
# in the oldest participants.
# Writes data/gaitquality/steps_person.csv.gz (participant x stepcount model;
# used by 07 when present) and
# data/gaitquality/steps_agreement.csv.
library(dplyr)
MIN_WEAR_H = as.numeric(Sys.getenv("GQ_MIN_WEAR_H", "16"))
MIN_DAYS = as.integer(Sys.getenv("GQ_MIN_DAYS", "3"))

dir = here::here("data", "gaitquality", "steps_compare")
ff = list.files(dir, pattern = "^fold_.*[0-9a-z]\\.csv\\.gz$", full.names = TRUE)
ff = ff[!grepl("_offsets\\.csv\\.gz$", ff)]
stopifnot(length(ff) > 0)
days = bind_rows(lapply(ff, readr::read_csv, show_col_types = FALSE,
                        col_types = readr::cols(id = "c", .default = "?")))
off = bind_rows(lapply(sub("\\.csv\\.gz$", "_offsets.csv.gz", ff),
                       function(f) if (file.exists(f)) {
                         readr::read_csv(f, show_col_types = FALSE,
                                         col_types = readr::cols(id = "c", .default = "?"))
                       }))
cat(length(ff), "fold files,", nrow(days), "participant-days,",
    n_distinct(days$id), "participants\n")
cat("stepcount clock shift (hours) vs the CSV:\n")
print(table(model = off$model, shift_h = off$shift_h, useNA = "ifany"))
cat("seconds from the CSV start to stepcount's first window after the shift:\n")
print(off %>% group_by(model) %>%
        summarise(q = list(stats::quantile(raw_s - 3600 * shift_h,
                                           c(0, .01, .5, .99, 1), na.rm = TRUE)),
                  .groups = "drop") %>% tidyr::unnest_wider(q))

models = sub("_steps$", "", grep("^(rf|ssl)_steps$", names(days), value = TRUE))
models = models[vapply(models, function(m) any(!is.na(days[[paste0(m, "_steps")]])),
                       logical(1))]
stopifnot(length(models) > 0)
cat("stepcount models:", paste(models, collapse = ", "), "\n")

scores = readr::read_csv(here::here("data", "gaitquality", "dlgi_scores.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
# valid days and person means per stepcount model (SSL may not have been run on
# everyone): one row per participant x model
person = bind_rows(lapply(models, function(m) {
  w = days[[paste0(m, "_wear_h")]]
  days[!is.na(w) & w >= MIN_WEAR_H & !is.na(days[[paste0(m, "_steps")]]), ] %>%
    filter(id %in% scores$id) %>%
    group_by(id) %>%
    summarise(n_days = n(), gq_steps = mean(gq_steps),
              gq_walk_min = mean(gq_walk_min),
              sc_steps = mean(.data[[paste0(m, "_steps")]]),
              sc_walk_min = mean(.data[[paste0(m, "_walk_min")]]),
              .groups = "drop") %>%
    filter(n_days >= MIN_DAYS) %>%
    mutate(stepcount = m)
})) %>%
  inner_join(scores %>% select(id, age, msex), by = "id")
cat("analytic sample:", nrow(scores), "| with >=", MIN_DAYS, "valid days (wear >=",
    MIN_WEAR_H, "h):\n")
print(table(person$stepcount))
readr::write_csv(person, here::here("data", "gaitquality", "steps_person.csv.gz"))

icc21 = function(x, y) {
  d = stats::na.omit(cbind(x, y))
  n = nrow(d)
  k = 2
  if (n < 3) return(NA_real_)
  gm = mean(d)
  msr = k * sum((rowMeans(d) - gm)^2) / (n - 1)
  msc = n * sum((colMeans(d) - gm)^2) / (k - 1)
  sse = sum((d - outer(rowMeans(d), rep(1, k)) - outer(rep(1, n), colMeans(d)) + gm)^2)
  mse = sse / ((n - 1) * (k - 1))
  (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
}
agree = function(d, x, y) {
  a = d[[x]]
  b = d[[y]]
  ok = is.finite(a) & is.finite(b)
  a = a[ok]
  b = b[ok]
  r = a / b
  r = r[is.finite(r)]
  diff = a - b
  tibble(n = length(a), mean_gq = mean(a), mean_sc = mean(b),
         ratio_median = stats::median(r), ratio_q25 = stats::quantile(r, .25),
         ratio_q75 = stats::quantile(r, .75),
         spearman = suppressWarnings(stats::cor(a, b, method = "spearman")),
         icc21 = icc21(a, b), ba_bias = mean(diff),
         ba_lo = mean(diff) - 1.96 * stats::sd(diff),
         ba_hi = mean(diff) + 1.96 * stats::sd(diff))
}
person = person %>%
  mutate(age_band = cut(age, c(19, 39, 59, 69, 79, Inf),
                        labels = c("20-39", "40-59", "60-69", "70-79", "80+")),
         sex = ifelse(msex == 1, "male", "female"))
tab = bind_rows(lapply(models, function(m) {
  p = person[person$stepcount == m, ]
  bind_rows(
    agree(p, "gq_steps", "sc_steps") %>%
      mutate(measure = "steps/day", group = "all"),
    agree(p, "gq_walk_min", "sc_walk_min") %>%
      mutate(measure = "walking min/day", group = "all"),
    bind_rows(lapply(split(p, p$age_band), agree, "gq_steps", "sc_steps"),
              .id = "group") %>%
      mutate(measure = "steps/day, by age"),
    bind_rows(lapply(split(p, p$sex), agree, "gq_steps", "sc_steps"),
              .id = "group") %>%
      mutate(measure = "steps/day, by sex")
  ) %>% mutate(stepcount = m)
})) %>%
  select(stepcount, measure, group, everything())
# day level (within-person tracking): Spearman of day-to-day deviations
for (m in models) {
  w = days[[paste0(m, "_wear_h")]]
  dv = days[!is.na(w) & w >= MIN_WEAR_H, ] %>%
    filter(id %in% person$id[person$stepcount == m],
           !is.na(.data[[paste0(m, "_steps")]])) %>%
    group_by(id) %>%
    mutate(a = gq_steps - mean(gq_steps),
           b = .data[[paste0(m, "_steps")]] - mean(.data[[paste0(m, "_steps")]])) %>%
    ungroup()
  cat(m, ": within-person day-to-day Spearman", round(stats::cor(dv$a, dv$b,
      method = "spearman", use = "complete.obs"), 3), "on", nrow(dv), "days\n")
}
readr::write_csv(tab, here::here("data", "gaitquality", "steps_agreement.csv"))
print(as.data.frame(tab %>% mutate(across(where(is.numeric), ~ signif(.x, 3)))),
      row.names = FALSE)
