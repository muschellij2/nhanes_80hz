# All-cause mortality and the DLGI in NHANES 2011-2014, aged 50 and over, as the
# paper's analysis (yonbrand/daily-living-gait-aging,
# src/dlgait/nhanes_analyses/survival.py; Table 3 and Supplementary Table 11).
#
# Sample: the analytic sample scored by 06_output_gaitquality_dlgi.R
#   (dlgi_scores.csv.gz), aged >= 50 (80 = "80 or older" kept), linked to the
#   public-use mortality file (2019 release, ELIGSTAT == 1), follow-up > 0,
#   and complete on all seven measures (five facets, DLGI, physical activity).
# Per measure:
#   - Cox hazard ratio per 1 SD (SD of this sample), adjusted for age, sex,
#     education, wear days, accelerometry season (May-October, RIDEXMON) and an
#     age-80 top-code indicator; weighted by the MEC weights (halved for the two
#     pooled cycles) rescaled for the accelerometry exclusions within
#     age x sex x race/ethnicity cells, with a cluster-robust SE on the PSUs.
#     (svycoxph with strata is reported too, as a design-based check.)
#   - Schoenfeld test of proportional hazards for the measure (unweighted).
#   - Discrimination (unweighted): out-of-fold Harrell's C of age + sex +
#     education with and without the measure, from 5-fold CV averaged over 20
#     shufflings, and the C of the measure alone; 1,000-resample subject
#     bootstrap of the C differences with the predictions held fixed.
# Plus the five facets jointly, and the five facets with physical activity.
# The paper fits sksurv's Cox with a small ridge (alpha 0.01) for the C
# models; here they are plain Cox models, a negligible difference.
# Every row also has an unweighted likelihood ratio test of the measure(s)
# given the covariates (nested Cox models).
# Plus, when 08b_steps_agreement.R has written steps_person.csv.gz: step
# count as a measure, and the DLGI and facets adjusted for it
# (mortality_steps.csv).
# Writes data/gaitquality/mortality_hr.csv and mortality_frame.csv.gz.
library(dplyr)
library(survival)

set.seed(20261217)
REPEATS = as.integer(Sys.getenv("GQ_MORT_REPEATS", "20"))
N_BOOT = as.integer(Sys.getenv("GQ_MORT_BOOT", "1000"))
# GQ_MORT_MIN_AGE changes the age floor (default 50, as the paper); other
# floors write their files with an _age<k> suffix so the 50+ results stay.
MIN_AGE = as.numeric(Sys.getenv("GQ_MORT_MIN_AGE", "50"))
SUFFIX = if (MIN_AGE == 50) "" else paste0("_age", MIN_AGE)
out_file = function(name, ext) {
  here::here("data", "gaitquality", paste0(name, SUFFIX, ext))
}
TOPCODE_AGE = 80
AGE_BANDS = c(20, 30, 40, 50, 60, 70, 80, 200)   # reweighting cells
MIN_CELL = 30
measures = c(L1 = "F2_gait_bout_characteristics", L2 = "F1_gait_quantity",
             L3 = "F3_within_bout_variability",
             L4 = "F4_bout_to_bout_variability",
             L5 = "F5_distribution_day_to_day", MI = "DLGI",
             PA = "physical_activity")
facets = measures[c("L1", "L2", "L3", "L4", "L5")]
covars = c("age", "msex", "educ", "wear_days", "season_summer", "age_topcode")
demog = c("age", "msex", "educ")

find_file = function(pattern, dirs) {
  hit = unlist(lapply(dirs[dir.exists(dirs)], list.files, pattern = pattern,
                      full.names = TRUE, ignore.case = TRUE))
  if (length(hit) == 0) {
    stop(pattern, " not found in: ", paste(dirs, collapse = ", "))
  }
  hit[1]
}
nh_dirs = here::here("data", c("demographics", "demographics/raw", "raw"))

# ---- mortality (NCHS public-use LMF, fixed width) -------------------------
read_lmf = function(path) {
  x = readr::read_fwf(
    path,
    readr::fwf_positions(c(1, 15, 16, 43, 46), c(6, 15, 16, 45, 48),
                         c("SEQN", "ELIGSTAT", "MORTSTAT", "PERMTH_INT",
                           "PERMTH_EXM")),
    col_types = "iiiii", na = c("", "."))
  x %>%
    filter(ELIGSTAT == 1, !is.na(MORTSTAT), !is.na(PERMTH_EXM),
           PERMTH_EXM >= 0) %>%
    transmute(id = as.character(SEQN), event = MORTSTAT,
              time_years = PERMTH_EXM / 12)
}
mort = bind_rows(
  read_lmf(find_file("NHANES_2011_2012_MORT_2019_PUBLIC\\.dat$", nh_dirs)),
  read_lmf(find_file("NHANES_2013_2014_MORT_2019_PUBLIC\\.dat$", nh_dirs)))
stopifnot(all(mort$event %in% 0:1), !anyDuplicated(mort$id))

# ---- design: weights, strata, PSUs, season, race/ethnicity -----------------
demo = bind_rows(lapply(c(G = 0, H = 1), function(i) {
  s = c("G", "H")[i + 1]
  x = haven::zap_labels(haven::read_xpt(find_file(sprintf("^DEMO_%s\\.XPT$", s),
                                                  nh_dirs)))
  tibble(id = as.character(x$SEQN),
         w = x$WTMEC2YR / 2,
         strata = paste0("c", i, "_", x$SDMVSTRA),
         psu = paste0("c", i, "_", x$SDMVSTRA, "_", x$SDMVPSU),
         age_demo = x$RIDAGEYR,
         msex_demo = ifelse(x$RIAGENDR == 1, 1, ifelse(x$RIAGENDR == 2, 0, NA)),
         eth = x$RIDRETH3,
         season_summer = ifelse(x$RIDEXMON == 2, 1,
                                ifelse(x$RIDEXMON == 1, 0, NA)))
})) %>%
  filter(!is.na(w))

# Scale the retained participants' weights so each age x sex x ethnicity cell
# keeps its weighted total from before the exclusions; cells with fewer than
# MIN_CELL retained pool to age x sex, then age, then everyone (the paper's
# reweight_accel).
reweight = function(design, keep_ids) {
  d = design %>%
    mutate(age_demo = ifelse(is.na(age_demo), median(age_demo, na.rm = TRUE),
                             age_demo),
           msex_demo = ifelse(is.na(msex_demo), -1, msex_demo),
           eth = ifelse(is.na(eth), -1, eth),
           band = as.character(findInterval(age_demo, AGE_BANDS)),
           band = ifelse(age_demo < AGE_BANDS[1], NA, band),
           fine = paste(band, msex_demo, eth, sep = "|"),
           mid = paste(band, msex_demo, sep = "|"),
           coarse = band,
           kept = id %in% keep_ids)
  ratio = rep(NA_real_, nrow(d))
  for (cell in c("fine", "mid", "coarse")) {
    r = d %>%
      group_by(.data[[cell]]) %>%
      summarise(before = sum(w), after = sum(w[kept]), n = sum(kept),
                .groups = "drop") %>%
      mutate(r = ifelse(n >= MIN_CELL & after > 0, before / after, NA))
    ratio = ifelse(is.na(ratio), r$r[match(d[[cell]], r[[cell]])], ratio)
  }
  ratio[is.na(ratio)] = sum(d$w) / sum(d$w[d$kept])
  d$w_adj = d$w * ratio
  d %>% filter(kept) %>% select(id, w = w_adj, w_raw = w, strata, psu)
}

# ---- the mortality sample --------------------------------------------------
scores = readr::read_csv(here::here("data", "gaitquality", "dlgi_scores.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
stopifnot(all(measures %in% names(scores)))
# reweighting uses the whole analytic sample (ages 20+), as the paper
design = reweight(demo, scores$id)

d = scores %>%
  inner_join(mort, by = "id") %>%
  left_join(demo %>% select(id, season_summer), by = "id") %>%
  left_join(design, by = "id") %>%
  filter(time_years > 0, age >= MIN_AGE) %>%
  filter(if_all(all_of(unname(measures)), ~ !is.na(.x) & is.finite(.x))) %>%
  mutate(age_topcode = as.integer(age >= TOPCODE_AGE))
cat("mortality sample, ages >=", MIN_AGE, ":", nrow(d), "participants,", sum(d$event), "deaths,",
    "mean age", round(mean(d$age), 1), ", mean follow-up",
    round(mean(d$time_years), 2), "years\n")
readr::write_csv(d, out_file("mortality_frame", ".csv.gz"))

# ---- helpers ---------------------------------------------------------------
oof_risk = function(X, time, event, repeats = REPEATS, k = 5) {
  X = scale(as.matrix(X))
  acc = numeric(nrow(X))
  for (rep in seq_len(repeats)) {
    fold = sample(rep_len(seq_len(k), nrow(X)))
    for (f in seq_len(k)) {
      tr = fold != f
      fit = coxph(Surv(time[tr], event[tr]) ~ X[tr, , drop = FALSE],
                  ties = "breslow")
      b = coef(fit)
      b[is.na(b)] = 0
      acc[!tr] = acc[!tr] + drop(X[!tr, , drop = FALSE] %*% b)
    }
  }
  acc / repeats
}
cindex = function(time, event, risk) {
  concordance(Surv(time, event) ~ risk, reverse = TRUE)$concordance
}
boot_dc = function(time, event, pairs, n = N_BOOT) {
  out = matrix(NA_real_, n, length(pairs))
  for (b in seq_len(n)) {
    i = sample.int(length(time), replace = TRUE)
    if (sum(event[i]) < 5) next
    out[b, ] = vapply(pairs, function(p) {
      cindex(time[i], event[i], p$full[i]) -
        if (is.null(p$base)) 0 else cindex(time[i], event[i], p$base[i])
    }, numeric(1))
  }
  out
}
ci = function(x) {
  x = x[is.finite(x)]
  if (length(x) < 20) return(c(NA, NA))
  unname(stats::quantile(x, c(0.025, 0.975)))
}
boot_p = function(draws, point) {
  draws = draws[is.finite(draws)]
  if (length(draws) < 20 || !is.finite(point)) return(NA_real_)
  max(mean(abs(draws - point) >= abs(point)), 1 / (length(draws) + 1))
}

# extra: covariates added to both the base and the full models (e.g. step
# count), so the C difference is what the measure adds beyond them
analyze = function(d, cols, label, extra = character(0)) {
  covars = c(covars, extra)
  demog = c(demog, extra)
  sub = d %>% select(all_of(c(cols, "time_years", "event", covars, "w", "psu",
                              "strata"))) %>%
    filter(stats::complete.cases(.))
  Z = sapply(cols, function(c) (sub[[c]] - mean(sub[[c]])) / sd(sub[[c]]))
  Z = matrix(Z, nrow = nrow(sub), dimnames = list(NULL, paste0("z", seq_along(cols))))
  df = cbind(sub, Z)
  zterms = colnames(Z)
  rhs = paste(c(zterms, covars[vapply(covars, function(c) sd(sub[[c]]) > 0,
                                      logical(1))]), collapse = " + ")
  row = tibble(metric = label, n = nrow(sub), deaths = sum(sub$event))
  # likelihood ratio test of the measure(s) given the covariates (and any
  # extra), unweighted: nested Cox models on the same participants
  base_rhs = paste(c("1", covars[vapply(covars, function(c) sd(sub[[c]]) > 0,
                                        logical(1))]), collapse = " + ")
  f0 = coxph(as.formula(paste("Surv(time_years, event) ~", base_rhs)),
             data = df, ties = "breslow")
  f1 = coxph(as.formula(paste("Surv(time_years, event) ~", rhs)), data = df,
             ties = "breslow")
  lrt = 2 * (f1$loglik[2] - f0$loglik[2])
  row = row %>%
    mutate(lrt_chisq = lrt, lrt_df = length(zterms),
           lrt_p = stats::pchisq(lrt, length(zterms), lower.tail = FALSE))
  if (length(cols) == 1) {
    fit = coxph(as.formula(paste("Surv(time_years, event) ~", rhs)), data = df,
                weights = w, cluster = psu, ties = "breslow")
    s = summary(fit)$coefficients["z1", ]
    se = s[["robust se"]]
    des = survey::svydesign(ids = ~psu, strata = ~strata, weights = ~w,
                            data = df, nest = TRUE)
    sfit = survey::svycoxph(as.formula(paste("Surv(time_years, event) ~", rhs)),
                            design = des)
    sse = sqrt(diag(vcov(sfit)))[["z1"]]
    ph = cox.zph(coxph(as.formula(paste("Surv(time_years, event) ~", rhs)),
                       data = df, ties = "breslow"), transform = "rank")
    row = row %>%
      mutate(hr_per_sd = exp(s[["coef"]]),
             hr_lo = exp(s[["coef"]] - 1.96 * se),
             hr_hi = exp(s[["coef"]] + 1.96 * se),
             hr_p = s[["Pr(>|z|)"]],
             svy_hr_lo = exp(coef(sfit)[["z1"]] - 1.96 * sse),
             svy_hr_hi = exp(coef(sfit)[["z1"]] + 1.96 * sse),
             ph_p = ph$table["z1", "p"])
  }
  tm = sub$time_years
  ev = sub$event
  Xd = as.matrix(sub[, demog])
  Xa = as.matrix(sub[, covars[vapply(covars, function(c) sd(sub[[c]]) > 0,
                                     logical(1))]])
  r_b = oof_risk(Xd, tm, ev)
  r_f = oof_risk(cbind(Xd, Z), tm, ev)
  r_ab = oof_risk(Xa, tm, ev)
  r_af = oof_risk(cbind(Xa, Z), tm, ev)
  pairs = list(list(full = r_f, base = r_b), list(full = r_af, base = r_ab))
  if (length(cols) == 1) {
    r_c = oof_risk(Z, tm, ev)
    pairs[[3]] = list(full = r_c, base = NULL)
  }
  bt = boot_dc(tm, ev, pairs)
  dc = cindex(tm, ev, r_f) - cindex(tm, ev, r_b)
  dcm = cindex(tm, ev, r_af) - cindex(tm, ev, r_ab)
  row = row %>%
    mutate(c_base = cindex(tm, ev, r_b), c_full = cindex(tm, ev, r_f),
           delta_c = dc, dc_lo = ci(bt[, 1])[1], dc_hi = ci(bt[, 1])[2],
           dc_p = boot_p(bt[, 1], dc),
           c_adj_base = cindex(tm, ev, r_ab), c_adj_full = cindex(tm, ev, r_af),
           delta_c_meas = dcm, dcm_lo = ci(bt[, 2])[1], dcm_hi = ci(bt[, 2])[2],
           dcm_p = boot_p(bt[, 2], dcm))
  if (length(cols) == 1) {
    cc = cindex(tm, ev, r_c)
    row = row %>% mutate(c_crude = cc, cc_lo = ci(bt[, 3] )[1],
                         cc_hi = ci(bt[, 3])[2])
  }
  row
}

rows = lapply(names(measures), function(k) {
  cat("measure", k, measures[[k]], "\n")
  analyze(d, measures[[k]], measures[[k]])
})
tbl = bind_rows(rows) %>%
  arrange(desc(abs(log(hr_per_sd))))
joint = bind_rows(
  analyze(d, unname(facets), "All facets (joint)"),
  analyze(d, unname(c(facets, measures["PA"])),
          "All facets + physical activity (joint)"))
out = bind_rows(tbl, joint) %>%
  mutate(mean_age = mean(d$age), mean_fu_years = mean(d$time_years))
readr::write_csv(out, out_file("mortality_hr", ".csv"))
print(out %>% select(metric, n, deaths, hr_per_sd, hr_lo, hr_hi, hr_p,
                     delta_c, dc_lo, dc_hi), width = Inf)

# ---- beyond step count -----------------------------------------------------
# When 08b_steps_agreement.R has run: stepcount's daily steps (mean over
# valid days) as a measure, and the DLGI and the facets with steps added to
# both the base and the full models, for each stepcount model present: SSL
# first (the primary model), then RF. All on the participants
# with steps, with the DLGI alone on that sample for comparison. Written to
# mortality_steps.csv.
steps_file = here::here("data", "gaitquality", "steps_person.csv.gz")
if (file.exists(steps_file)) {
  sp = readr::read_csv(steps_file, col_types = readr::cols(id = "c", .default = "?"))
  # every stepcount model present, ssl (the one in use) first
  sc_models = intersect(c("ssl", "rf"), unique(sp$stepcount))
  srows = bind_rows(lapply(sc_models, function(m) {
    ds = d %>%
      inner_join(sp %>% filter(stepcount == m) %>%
                   select(id, sc_steps, gq_steps), by = "id") %>%
      mutate(sc_steps_k = sc_steps / 1000, gq_steps_k = gq_steps / 1000)
    cat("beyond steps: stepcount", m, "|", nrow(ds), "of", nrow(d),
        "participants have steps\n")
    bind_rows(
      analyze(ds, "sc_steps_k", paste0("stepcount (", m, ") steps/day")),
      analyze(ds, "gq_steps_k", "gaitquality steps/day"),
      analyze(ds, "DLGI", "DLGI (same sample)"),
      analyze(ds, "DLGI", paste0("DLGI adjusted for stepcount steps"),
              extra = "sc_steps_k"),
      analyze(ds, unname(facets), "All facets adjusted for stepcount steps",
              extra = "sc_steps_k"),
      analyze(ds, unname(measures["PA"]),
              "physical activity adjusted for stepcount steps",
              extra = "sc_steps_k")
    ) %>%
      mutate(stepcount = m)
  }))
  readr::write_csv(srows, out_file("mortality_steps", ".csv"))
  print(srows %>% select(stepcount, metric, n, deaths, hr_per_sd, hr_lo, hr_hi, hr_p,
                         lrt_chisq, lrt_p, c_base, c_full, delta_c, dc_lo,
                         dc_hi), width = Inf)
} else {
  cat("no", steps_file, "(run 08_compare_steps.R and 08b): skipping the",
      "step-adjusted models\n")
}
