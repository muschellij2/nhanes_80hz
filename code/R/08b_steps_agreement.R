# Agreement between gaitquality's (ElderNet) daily step totals and stepcount's,
# on the same participant-days, from the per-fold output of 08_compare_steps.R
# (which puts stepcount on the recording's clock before dates are matched).
#
# The two count different things, so a gap is expected rather than surprising:
# gaitquality counts steps only inside detected gait bouts of at least 10 s,
# while stepcount counts every step it detects, bout or not. In the ElderNet
# validation (TVS) the bout-restricted count runs roughly 10% below a
# step-for-step counter, with a bigger shortfall in slow walkers, and the gap
# is expected to widen with age (shorter, slower bouts, more steps outside
# bouts). This script measures that: the per-person ratio and Bland-Altman
# agreement, overall, by age group, sex and walking speed, and day to day.
# There is no reference here: this is agreement, not accuracy.
#
# Because the expectation is multiplicative ("about 10% lower"), the primary
# Bland-Altman is on the log scale, where the bias is a ratio and the limits of
# agreement are ratios; the absolute-difference version is reported too.
#
# Days: gaitquality's processed days that stepcount covers whole (24 h) with
# at least GQ_MIN_WEAR_H hours of wear (default 16). Participants: the DLGI
# analytic sample (>= 3 wear days, complete sex and education) with at least
# GQ_MIN_DAYS such days (default 3). Every stepcount model present (rf, ssl) is
# tabulated; the trend models and figures use GQ_SC_MODEL (default ssl, the
# model in use, else the model with the most participants).
#
# Writes to data/gaitquality:
#   steps_person.csv.gz            participant x stepcount model (used by 07)
#   steps_agreement_person.csv.gz  the primary model's participants
#   steps_agreement_summary.csv    bias, limits of agreement and ratios,
#                                  overall and by age group / sex / speed
#                                  quintile, per stepcount model
#   steps_agreement_trend.csv      the ratio against age and speed
#   figures/steps_*.png            Bland-Altman and ratio plots
library(dplyr)
library(ggplot2)

MIN_WEAR_H = as.numeric(Sys.getenv("GQ_MIN_WEAR_H", "16"))
MIN_DAYS = as.integer(Sys.getenv("GQ_MIN_DAYS", "3"))
AGE_BANDS = c(20, 30, 40, 50, 60, 70, 80, Inf)
figdir = here::here("data", "gaitquality", "figures")
dir.create(figdir, showWarnings = FALSE, recursive = TRUE)

band_label = function(age) {
  i = findInterval(age, AGE_BANDS)
  lab = c("20-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+")
  factor(lab[i], levels = lab)
}
read_c = function(f) {
  readr::read_csv(f, show_col_types = FALSE,
                  col_types = readr::cols(id = "c", .default = "?"))
}

# ---- the participant-days -------------------------------------------------
dir = here::here("data", "gaitquality", "steps_compare")
ff = list.files(dir, pattern = "^fold_.*\\.csv\\.gz$", full.names = TRUE)
ff = ff[!grepl("_offsets\\.csv\\.gz$", ff)]
stopifnot(length(ff) > 0)
daily = bind_rows(lapply(ff, read_c))
off = bind_rows(lapply(sub("\\.csv\\.gz$", "_offsets.csv.gz", ff),
                       function(f) if (file.exists(f)) read_c(f)))
cat(nrow(daily), "participant-days from", n_distinct(daily$id),
    "participants, in", length(ff), "fold files\n")
stopifnot(!anyDuplicated(daily[, c("id", "date")]))

# the clock check of 08: whole-hour shifts are expected (time zone of the R
# session that wrote stepcount's times) and removed; the remainder should be
# about 0 s
cat("stepcount clock shift (hours) vs the CSV, removed in 08:\n")
print(table(model = off$model, shift_h = off$shift_h, useNA = "ifany"))
cat("seconds from the CSV start to stepcount's first window after the shift:\n")
print(off %>% group_by(model) %>%
        summarise(q = list(stats::quantile(raw_s - 3600 * shift_h,
                                           c(0, .01, .5, .99, 1), na.rm = TRUE)),
                  .groups = "drop") %>% tidyr::unnest_wider(q))

models = sub("_steps$", "", grep("^(rf|ssl)_steps$", names(daily), value = TRUE))
models = models[vapply(models, function(m) any(!is.na(daily[[paste0(m, "_steps")]])),
                       logical(1))]
stopifnot(length(models) > 0)

# ---- participant covariates and the analytic sample -----------------------
cohort = read_c(here::here("data", "gaitquality", "cohort.csv.gz")) %>%
  select(id, age, msex, educ)
feat = read_c(here::here("data", "gaitquality", "features.csv.gz")) %>%
  select(id, wear_days, bout_speed_median, bout_cadence_median,
         daily_step_count_mean)

person_for = function(m) {
  sc = daily[[paste0(m, "_steps")]]
  cover = daily[[paste0(m, "_cover_h")]]
  wear = daily[[paste0(m, "_wear_h")]]
  ok = !is.na(sc) & !is.na(cover) & cover >= 24 - 1e-6 &
    !is.na(wear) & wear >= MIN_WEAR_H
  cat(m, ":", sum(is.na(sc)), "days with no stepcount result;",
      sum(!is.na(sc) & !(cover >= 24 - 1e-6)), "partly covered;",
      sum(!is.na(sc) & cover >= 24 - 1e-6 & !(wear >= MIN_WEAR_H)),
      "with wear <", MIN_WEAR_H, "h; all dropped. Kept", sum(ok), "\n")
  dd = daily[ok, ]
  # the detection / counting split of 08 (absent from fold files written
  # before it was added)
  for (v in split_cols) {
    src = paste0(m, "_", v)
    dd[[paste0("sc_", v)]] = if (src %in% names(dd)) dd[[src]] else NA_real_
  }
  dd %>%
    mutate(sc_steps = .data[[paste0(m, "_steps")]],
           sc_walk_min = .data[[paste0(m, "_walk_min")]],
           sc_nonwear_frac = 1 - .data[[paste0(m, "_wear_h")]] / 24) %>%
    group_by(id, version) %>%
    summarise(n_days = n(), min_bouts = min(gq_n_bouts),
              gq = mean(gq_steps), sc = mean(sc_steps),
              gq_walk = mean(gq_walk_min), sc_walk = mean(sc_walk_min),
              nonwear_frac = mean(sc_nonwear_frac),
              across(all_of(paste0("sc_", split_cols)), mean),
              .groups = "drop") %>%
    inner_join(cohort, by = "id") %>%
    inner_join(feat, by = "id") %>%
    filter(n_days >= MIN_DAYS, wear_days >= 3, !is.na(msex), !is.na(educ)) %>%
    mutate(stepcount = m,
           diff = gq - sc, avg = (gq + sc) / 2,
           ratio = gq / sc, log_ratio = log(gq) - log(sc),
           age_group = band_label(age),
           sex = ifelse(msex == 1, "male", "female"),
           speed_q = cut(bout_speed_median,
                         quantile(bout_speed_median, 0:5 / 5, na.rm = TRUE),
                         include.lowest = TRUE, labels = paste0("Q", 1:5)))
}
split_cols = c("steps_in_gq", "walk_min_in_gq", "steps_run1", "steps_run2_5",
               "steps_run6p", "steps_nonwalk")
persons = bind_rows(lapply(models, person_for))
cat("analytic participants with >=", MIN_DAYS, "valid days, per model:\n")
print(table(persons$stepcount))
readr::write_csv(persons %>% select(id, version, stepcount, n_days,
                                    gq_steps = gq, sc_steps = sc,
                                    gq_walk_min = gq_walk, sc_walk_min = sc_walk,
                                    starts_with("sc_steps_"), sc_walk_min_in_gq),
                 here::here("data", "gaitquality", "steps_person.csv.gz"))

# gaitquality's own person-level mean (features' daily_step_count_mean, over
# the days it has bouts) must equal the mean of the rebuilt daily totals for
# participants with every day kept and a bout on each; a mismatch means the
# daily totals were rebuilt wrongly
chk = persons %>% filter(stepcount == models[1], n_days == wear_days,
                         min_bouts > 0)
if (nrow(chk)) {
  worst = max(abs(chk$gq - chk$daily_step_count_mean) /
                pmax(chk$daily_step_count_mean, 1))
  cat("largest relative gap between the rebuilt daily mean and features'",
      "daily_step_count_mean (", nrow(chk), "participants with every day",
      "kept):", signif(worst, 3), "\n")
  stopifnot(worst < 1e-6)
}

SC = Sys.getenv("GQ_SC_MODEL",
               if ("ssl" %in% models) "ssl" else names(which.max(table(persons$stepcount))))
stopifnot(SC %in% models)
cat("primary stepcount model (trend and figures):", SC, "\n")
p = persons %>% filter(stepcount == SC)
finite_lr = is.finite(p$log_ratio)
cat(sum(!finite_lr), "participants dropped from the log-scale analysis",
    "(zero steps in one method)\n")
readr::write_csv(p, here::here("data", "gaitquality",
                               "steps_agreement_person.csv.gz"))

# ---- agreement ------------------------------------------------------------
# Bland-Altman on both scales, for a group of participants
agree = function(d, label, group = "overall") {
  # ratios only where both methods counted steps (0/0 is NaN, x/0 is Inf)
  ok = is.finite(d$log_ratio)
  lr = d$log_ratio[ok]
  rt = d$ratio[ok]
  tibble(
    group = group, level = label, n = nrow(d), n_ratio = sum(ok),
    gq_mean = mean(d$gq), sc_mean = mean(d$sc),
    # absolute scale
    bias = mean(d$diff), bias_sd = sd(d$diff),
    loa_lo = mean(d$diff) - 1.96 * sd(d$diff),
    loa_hi = mean(d$diff) + 1.96 * sd(d$diff),
    bias_ci_lo = mean(d$diff) - 1.96 * sd(d$diff) / sqrt(nrow(d)),
    bias_ci_hi = mean(d$diff) + 1.96 * sd(d$diff) / sqrt(nrow(d)),
    # log scale: a ratio and ratio limits of agreement
    ratio_geom = exp(mean(lr)), ratio_median = median(rt),
    ratio_q25 = quantile(rt, 0.25, names = FALSE),
    ratio_q75 = quantile(rt, 0.75, names = FALSE),
    ratio_loa_lo = exp(mean(lr) - 1.96 * sd(lr)),
    ratio_loa_hi = exp(mean(lr) + 1.96 * sd(lr)),
    pct_lower = 100 * (1 - exp(mean(lr))),
    r_pearson = cor(d$gq, d$sc), r_spearman = cor(d$gq, d$sc, method = "spearman"),
    walk_ratio_median = median((d$gq_walk / d$sc_walk)[is.finite(d$gq_walk / d$sc_walk)]),
    median_speed = median(d$bout_speed_median, na.rm = TRUE),
    median_age = median(d$age))
}
by_group = function(d, col, group) {
  d %>% filter(!is.na(.data[[col]])) %>% group_split(.data[[col]]) %>%
    lapply(function(x) agree(x, as.character(x[[col]][1]), group)) %>%
    bind_rows()
}

summ = bind_rows(lapply(models, function(m) {
  d = persons %>% filter(stepcount == m)
  bind_rows(agree(d, "all"), by_group(d, "age_group", "age_group"),
            by_group(d, "sex", "sex"),
            by_group(d, "speed_q", "speed_quintile")) %>%
    mutate(stepcount = m, .before = 1)
}))
readr::write_csv(summ, here::here("data", "gaitquality",
                                  "steps_agreement_summary.csv"))
print(summ %>% select(stepcount, group, level, n, gq_mean, sc_mean, ratio_geom,
                      pct_lower, ratio_loa_lo, ratio_loa_hi, bias, loa_lo,
                      loa_hi, r_pearson), width = Inf)

# day to day within a person: Spearman of each day's deviation from the
# person's mean (do the two methods agree on which days were busier?)
for (m in models) {
  ids = persons$id[persons$stepcount == m]
  cover = daily[[paste0(m, "_cover_h")]]
  wear = daily[[paste0(m, "_wear_h")]]
  dv = daily[!is.na(cover) & cover >= 24 - 1e-6 & !is.na(wear) &
               wear >= MIN_WEAR_H & daily$id %in% ids, ] %>%
    filter(!is.na(.data[[paste0(m, "_steps")]])) %>%
    group_by(id) %>%
    mutate(a = gq_steps - mean(gq_steps),
           b = .data[[paste0(m, "_steps")]] - mean(.data[[paste0(m, "_steps")]])) %>%
    ungroup()
  cat(m, ": within-person day-to-day Spearman",
      round(stats::cor(dv$a, dv$b, method = "spearman", use = "complete.obs"), 3),
      "on", nrow(dv), "days\n")
}

# Does the gap grow with age, and is it bigger in slow walkers? Both on the
# log scale, so the coefficients are proportional changes in the ratio.
pf = p[finite_lr, ]
m_age = lm(log_ratio ~ age, data = pf)
m_speed = lm(log_ratio ~ bout_speed_median, data = pf)
m_both = lm(log_ratio ~ age + bout_speed_median, data = pf)
trend = bind_rows(
  tibble(model = "log_ratio ~ age", term = "age",
         est = coef(m_age)[["age"]], se = summary(m_age)$coefficients["age", 2]),
  tibble(model = "log_ratio ~ speed", term = "bout_speed_median",
         est = coef(m_speed)[["bout_speed_median"]],
         se = summary(m_speed)$coefficients["bout_speed_median", 2]),
  tibble(model = "log_ratio ~ age + speed", term = names(coef(m_both))[-1],
         est = coef(m_both)[-1],
         se = summary(m_both)$coefficients[-1, 2])) %>%
  mutate(stepcount = SC,
         pct_per_unit = 100 * (exp(est) - 1),
         lo = 100 * (exp(est - 1.96 * se) - 1),
         hi = 100 * (exp(est + 1.96 * se) - 1))
readr::write_csv(trend, here::here("data", "gaitquality",
                                   "steps_agreement_trend.csv"))
cat("\ntrend in the ratio (percent change per unit):\n")
print(trend %>% select(model, term, pct_per_unit, lo, hi))

# ---- where the gap comes from ---------------------------------------------
# stepcount's steps split by whether gaitquality saw a bout at that time
# (inside = the same seconds counted by both, so gq / sc_in_gq is counting;
# outside = walking gaitquality did not detect or kept out of its >= 10 s
# bouts) and by the length of stepcount's own walking runs.
if (!all(is.na(persons$sc_steps_in_gq))) {
  decomp_for = function(d, label, group) {
    ok = d$gq > 0 & d$sc_steps_in_gq > 0
    tibble(group = group, level = label, n = nrow(d),
           gq = mean(d$gq), sc = mean(d$sc),
           sc_in_gq = mean(d$sc_steps_in_gq),
           sc_out_gq = mean(d$sc - d$sc_steps_in_gq),
           pct_sc_in_gq = 100 * sum(d$sc_steps_in_gq) / sum(d$sc),
           # counting: gaitquality's steps over stepcount's in the same time
           count_ratio = sum(d$gq) / sum(d$sc_steps_in_gq),
           count_ratio_geom = exp(mean(log(d$gq[ok] / d$sc_steps_in_gq[ok]))),
           # detection: the share of the gap from steps outside the bouts
           pct_gap_outside = 100 * sum(d$sc - d$sc_steps_in_gq) /
             sum(d$sc - d$gq),
           pct_sc_run1 = 100 * sum(d$sc_steps_run1) / sum(d$sc),
           pct_sc_run2_5 = 100 * sum(d$sc_steps_run2_5) / sum(d$sc),
           pct_sc_run6p = 100 * sum(d$sc_steps_run6p) / sum(d$sc),
           pct_sc_nonwalk = 100 * sum(d$sc_steps_nonwalk) / sum(d$sc),
           gq_walk_min = mean(d$gq_walk), sc_walk_min = mean(d$sc_walk),
           sc_walk_min_in_gq = mean(d$sc_walk_min_in_gq))
  }
  decomp = bind_rows(lapply(models, function(m) {
    d = persons %>% filter(stepcount == m)
    split_by = function(col, group) {
      d %>% filter(!is.na(.data[[col]])) %>% group_split(.data[[col]]) %>%
        lapply(function(x) decomp_for(x, as.character(x[[col]][1]), group)) %>%
        bind_rows()
    }
    bind_rows(decomp_for(d, "all", "overall"), split_by("age_group", "age_group"),
              split_by("speed_q", "speed_quintile")) %>%
      mutate(stepcount = m, .before = 1)
  }))
  readr::write_csv(decomp, here::here("data", "gaitquality",
                                      "steps_decomposition.csv"))
  cat("
where the gap comes from (steps/day; pct of stepcount's steps):\n")
  print(decomp %>% select(stepcount, group, level, n, gq, sc, sc_in_gq,
                          sc_out_gq, count_ratio, pct_gap_outside, pct_sc_run1,
                          pct_sc_run2_5, pct_sc_run6p), width = Inf, n = Inf)
} else {
  cat("no in-bout split in the fold files (rerun 08 with GQ_FORCE=1)\n")
}

# ---- plots ----------------------------------------------------------------
theme_set(theme_bw(base_size = 11))
ba_lines = function(bias, lo, hi) {
  list(geom_hline(yintercept = bias, colour = "#2166ac", linewidth = 0.6),
       geom_hline(yintercept = c(lo, hi), colour = "#2166ac",
                  linetype = "dashed", linewidth = 0.5))
}
summ = summ %>% filter(stepcount == SC)
all_row = summ %>% filter(group == "overall")

g1 = ggplot(p, aes(avg, diff)) +
  geom_point(alpha = 0.15, size = 0.5) +
  geom_smooth(method = "loess", se = FALSE, colour = "#b2182b", linewidth = 0.7) +
  ba_lines(all_row$bias, all_row$loa_lo, all_row$loa_hi) +
  geom_hline(yintercept = 0, colour = "grey40", linewidth = 0.3) +
  labs(x = "Mean of the two daily step counts",
       y = "gaitquality - stepcount (steps/day)",
       title = "Bland-Altman: mean daily steps, per participant",
       subtitle = sprintf("bias %.0f steps/day, limits of agreement %.0f to %.0f; n = %d",
                          all_row$bias, all_row$loa_lo, all_row$loa_hi, all_row$n))
ggsave(file.path(figdir, "steps_bland_altman.png"), g1, width = 7, height = 5,
       dpi = 150)

g2 = ggplot(pf, aes(avg, exp(log_ratio))) +
  geom_point(alpha = 0.15, size = 0.5) +
  geom_smooth(method = "loess", se = FALSE, colour = "#b2182b", linewidth = 0.7) +
  ba_lines(all_row$ratio_geom, all_row$ratio_loa_lo, all_row$ratio_loa_hi) +
  geom_hline(yintercept = 1, colour = "grey40", linewidth = 0.3) +
  scale_y_log10() +
  labs(x = "Mean of the two daily step counts",
       y = "gaitquality / stepcount",
       title = "Bland-Altman on the log scale: ratio of mean daily steps",
       subtitle = sprintf("ratio %.3f (%.1f%% lower), limits %.2f to %.2f",
                          all_row$ratio_geom, all_row$pct_lower,
                          all_row$ratio_loa_lo, all_row$ratio_loa_hi))
ggsave(file.path(figdir, "steps_bland_altman_log.png"), g2, width = 7,
       height = 5, dpi = 150)

g3 = ggplot(pf, aes(avg, diff)) +
  geom_point(alpha = 0.2, size = 0.4) +
  geom_hline(yintercept = 0, colour = "grey40", linewidth = 0.3) +
  geom_hline(data = summ %>% filter(group == "age_group"),
             aes(yintercept = bias), colour = "#2166ac") +
  geom_hline(data = summ %>% filter(group == "age_group"),
             aes(yintercept = loa_lo), colour = "#2166ac", linetype = "dashed") +
  geom_hline(data = summ %>% filter(group == "age_group"),
             aes(yintercept = loa_hi), colour = "#2166ac", linetype = "dashed") +
  facet_wrap(~ age_group) +
  labs(x = "Mean of the two daily step counts",
       y = "gaitquality - stepcount (steps/day)",
       title = "Bland-Altman by age group")
ggsave(file.path(figdir, "steps_bland_altman_by_age.png"), g3, width = 9,
       height = 6, dpi = 150)

g4 = ggplot(pf, aes(age_group, exp(log_ratio))) +
  geom_hline(yintercept = c(1, 0.9), colour = c("grey40", "#b2182b"),
             linetype = c("solid", "dashed")) +
  geom_boxplot(outlier.size = 0.3, fill = "grey90") +
  scale_y_log10(limits = c(0.1, 2)) +
  labs(x = "Age group", y = "gaitquality / stepcount",
       title = "Ratio of daily steps by age group",
       subtitle = "dashed line: the 10% shortfall expected from TVS")
ggsave(file.path(figdir, "steps_ratio_by_age.png"), g4, width = 7, height = 5,
       dpi = 150)

g5 = ggplot(pf, aes(bout_speed_median, exp(log_ratio))) +
  geom_point(alpha = 0.15, size = 0.5) +
  geom_smooth(method = "loess", se = TRUE, colour = "#b2182b", linewidth = 0.7) +
  geom_hline(yintercept = 1, colour = "grey40", linewidth = 0.3) +
  scale_y_log10(limits = c(0.1, 2)) +
  labs(x = "Median bout walking speed (m/s)", y = "gaitquality / stepcount",
       title = "Ratio of daily steps against walking speed",
       subtitle = "a steeper fall at low speed is the expected slow-walker gap")
ggsave(file.path(figdir, "steps_ratio_by_speed.png"), g5, width = 7, height = 5,
       dpi = 150)

g6 = ggplot(p, aes(sc, gq, colour = age)) +
  geom_abline(slope = 1, intercept = 0, colour = "grey40") +
  geom_point(alpha = 0.3, size = 0.5) +
  scale_colour_viridis_c(option = "C") +
  coord_equal() +
  labs(x = "stepcount mean daily steps", y = "gaitquality mean daily steps",
       title = "Mean daily steps, the two methods")
ggsave(file.path(figdir, "steps_scatter.png"), g6, width = 6.5, height = 6,
       dpi = 150)

cat("\nfigures written to", figdir, "\n")
