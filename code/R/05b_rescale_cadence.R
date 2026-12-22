# Convert gaitquality results made with cadence max_mu 160 (gaitquality
# 0.1.0, "dlgi" settings) to max_mu 150 (gaitquality >= 0.2.0), without
# rerunning ElderNet.
#
# Why this is exact: the cadence head is max_mu * sigmoid(x), so every
# cadence scales by 150/160 and nothing else in the pipeline uses it.
# Detection, bouts, steps, speed, stride length, regularity and the signal
# features are unchanged. Per participant:
#   windows$cadence, bouts$cadence           x 150/160
#   windows/bouts$gait_length_indirect        x 160/150 (120 * speed / cadence)
#   settings$cadence_max_mu                   160 -> 150
#   features                                  recomputed from the bouts,
#                                             windows and daily PA
#                                             (gq_aggregate, as
#                                             gq_features(recompute = TRUE))
#   provenance                                the key of this install, so
#                                             new 05 runs (under 0.2.0) and
#                                             converted results share one key;
#                                             the old provenance is kept in
#                                             provenance$rescaled_from
# Results that failed wear-time validation have no cadence or features: only
# their settings and provenance change.
#
# Install gaitquality >= 0.2.0 first. Run as an array (fold from
# SLURM_ARRAY_TASK_ID, as 05) or all at once; converted participants are
# skipped, so it can be resubmitted. Each file is written to a temporary
# name and renamed, the full result before the summary, as in 05.
#
# Check first: GQ_VERIFY=2 runs gaitquality() afresh under 0.2.0 on the first
# 2 converted participants of the fold and compares every cadence, bout and
# metric with the converted result (about 45 min per participant on 1 CPU).
library(dplyr)
options(gaitquality.torch = "torch==2.10.*")
library(gaitquality)
source(here::here("code", "R", "utils.R"))
source(here::here("code", "R", "gaitquality_provenance.R"))

if (utils::packageVersion("gaitquality") < "0.2.0") {
  stop("install gaitquality >= 0.2.0 first (cadence max_mu 150 for dlgi)")
}
new_mu = gaitquality:::gq_cadence_max_mu("dlgi")
stopifnot(new_mu == 150)

# must match 05_output_run_gaitquality.R
gq_args = list(
  settings = "dlgi",
  sample_rate = 80,
  csv_txyz = "HEADER_TIMESTAMP,X,Y,Z"
)

cohort = readr::read_csv(here::here("data", "gaitquality", "cohort.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
cohort$summary_file = summary_file(cohort$gaitquality_file)
ifold = get_fold()
if (!all(is.na(ifold))) {
  cohort = cohort %>% filter(fold %in% ifold)
}
have = cohort %>% filter(file.exists(summary_file),
                         file.exists(gaitquality_file))
cat(nrow(have), "of", nrow(cohort), "participants have results in this fold\n")

torch = reticulate::import("torch")
prov = gq_provenance(torch, gq_args)
cat("provenance key of this install:", prov$key_hash, "(gaitquality",
    prov$key$gaitquality, ")\n")

save_atomic = function(object, file) {
  tmp = paste0(file, ".tmp")
  saveRDS(object, tmp)
  stopifnot(file.rename(tmp, file))
}

rescale = function(out, f) {
  for (tab in c("windows", "bouts")) {
    d = out[[tab]]
    if (is.null(d) || nrow(d) == 0) next
    if ("cadence" %in% names(d)) d$cadence = d$cadence * f
    if ("gait_length_indirect" %in% names(d)) {
      d$gait_length_indirect = d$gait_length_indirect / f
    }
    out[[tab]] = d
  }
  out
}

# the summary 05 writes, from a full result (last, as in 05)
write_summary = function(out, idf) {
  save_atomic(list(id = idf$id, version = idf$version,
                   info = out$info, settings = out$settings,
                   features = out$features, provenance = out$provenance,
                   full_md5 = unname(tools::md5sum(idf$gaitquality_file)),
                   full_size = file.size(idf$gaitquality_file)),
              idf$summary_file)
}

n_done = n_skip = n_fail = n_repair = 0
converted = character(0)
for (i in seq_len(nrow(have))) {
  idf = have[i, ]
  s = readRDS(idf$summary_file)
  old_mu = s$settings$cadence_max_mu
  if (identical(s$provenance$key_hash, prov$key_hash) &&
      isTRUE(all.equal(old_mu, new_mu))) {
    n_skip = n_skip + 1
    next
  }
  res = try({
    out = readRDS(idf$gaitquality_file)
    status = "converted"
    if (!is.null(s$full_md5) &&
        unname(tools::md5sum(idf$gaitquality_file)) != s$full_md5) {
      # a job killed between the two writes leaves a converted full result
      # beside its old summary: rebuild the summary from the full result.
      # Any other mismatch is an error.
      if (identical(out$provenance$key_hash, prov$key_hash) &&
          isTRUE(all.equal(out$settings$cadence_max_mu, new_mu)) &&
          !is.null(out$provenance$rescale)) {
        status = "repaired"
      } else {
        stop("full result does not match the md5 in its summary")
      }
    }
    if (status == "converted") {
      if (!identical(out$settings$preset, "dlgi") || is.null(old_mu)) {
        stop("not a dlgi result with a recorded cadence_max_mu")
      }
      f = new_mu / old_mu
      out = rescale(out, f)
      out$settings$cadence_max_mu = new_mu
      if (!is.null(out$features) && !is.null(out$bouts)) {
        out$features = gaitquality:::gq_aggregate(out)
      }
      p = prov
      p$rescaled_from = out$provenance
      p$rescale = list(factor = f, from_max_mu = old_mu, to_max_mu = new_mu,
                       script = "05b_rescale_cadence.R",
                       time = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z"))
      out$provenance = p
      save_atomic(out, idf$gaitquality_file)
    }
    write_summary(out, idf)
    status
  })
  if (inherits(res, "try-error")) {
    n_fail = n_fail + 1
    message("FAILED ", idf$id, ": ", as.character(res))
    next
  }
  if (res == "repaired") {
    n_repair = n_repair + 1
    message("summary rebuilt from the converted full result: ", idf$id)
  } else {
    n_done = n_done + 1
  }
  if (isTRUE(out$info$Processed)) converted = c(converted, idf$id)
  if (n_done > 0 && n_done %% 50 == 0 && res == "converted") {
    cat(format(Sys.time()), n_done, "converted\n")
  }
}
cat("converted", n_done, "| already converted", n_skip, "| failed", n_fail,
    "| summaries rebuilt", n_repair, "\n")

# --- optional check against a fresh 0.2.0 run --------------------------------
# Compares the converted result with gaitquality() run afresh: the same rows,
# columns and missing values in windows, bouts, daily and features; numbers
# within a relative tolerance (float32 predictions differ at about 1e-7, the
# 160 -> 150 change itself is 6%); identical settings and info. Stops if any
# check fails.
n_verify = as.integer(Sys.getenv("GQ_VERIFY", "0"))
tol = 1e-3
if (!is.na(n_verify) && n_verify > 0 && length(converted) > 0) {
  models = gq_load_models(settings = gq_args$settings, download = FALSE)
  rel = function(a, b) {
    ok = is.finite(a) & is.finite(b)
    if (!any(ok)) return(0)
    max(abs(a[ok] - b[ok]) / pmax(abs(b[ok]), 1e-8))
  }
  # differences between two tables: a character vector of problems and the
  # largest relative difference of each numeric column
  compare = function(conv, fresh, name) {
    if (is.null(conv) && is.null(fresh)) return(list(problems = character(0)))
    conv = as.data.frame(conv)
    fresh = as.data.frame(fresh)
    if (!identical(dim(conv), dim(fresh))) {
      return(list(problems = paste0(name, ": dimensions ",
                                    paste(dim(conv), collapse = "x"), " vs ",
                                    paste(dim(fresh), collapse = "x"))))
    }
    if (!identical(sort(names(conv)), sort(names(fresh)))) {
      return(list(problems = paste0(name, ": different columns: ",
        paste(union(setdiff(names(conv), names(fresh)),
                    setdiff(names(fresh), names(conv))), collapse = ", "))))
    }
    problems = character(0)
    d = numeric(0)
    for (k in names(fresh)) {
      a = conv[[k]]
      b = fresh[[k]]
      if (is.numeric(b) || is.logical(b)) {
        a = as.numeric(a)
        b = as.numeric(b)
        if (!identical(is.na(a), is.na(b)) ||
            !identical(is.infinite(a), is.infinite(b))) {
          problems = c(problems, paste0(name, "$", k, ": missing values differ"))
        }
        d[k] = rel(a, b)
      } else if (!identical(as.character(a), as.character(b))) {
        problems = c(problems, paste0(name, "$", k, ": values differ"))
      }
    }
    big = d[d > tol]
    if (length(big)) {
      problems = c(problems, paste0(name, "$", names(big), ": relative ",
                                    "difference ", signif(big, 3)))
    }
    list(problems = problems, d = d)
  }
  all_problems = character(0)
  for (id in head(converted, n_verify)) {
    idf = have[have$id == id, ]
    conv = readRDS(idf$gaitquality_file)
    fresh = do.call(gaitquality, c(list(idf$csv_file, models = models,
                                        verbose = FALSE), gq_args))
    res = lapply(c("windows", "bouts", "daily", "features"), function(tab) {
      compare(conv[[tab]], fresh[[tab]], tab)
    })
    names(res) = c("windows", "bouts", "daily", "features")
    problems = unlist(lapply(res, `[[`, "problems"), use.names = FALSE)
    if (!isTRUE(all.equal(conv$settings, fresh$settings))) {
      problems = c(problems, "settings differ")
    }
    # 05 adds the run time to info; gaitquality() itself does not
    info_c = conv$info[setdiff(names(conv$info), "ElapsedMinutes")]
    if (!isTRUE(all.equal(info_c, fresh$info))) {
      problems = c(problems, "info differs")
    }
    cat("verify", id, ": same bouts", nrow(conv$bouts) == nrow(fresh$bouts),
        "| max relative difference:\n")
    print(signif(c(
      windows_cadence = unname(res$windows$d["cadence"]),
      bouts_cadence = unname(res$bouts$d["cadence"]),
      bouts_gait_length_indirect = unname(res$bouts$d["gait_length_indirect"]),
      windows = max(c(0, res$windows$d)), bouts = max(c(0, res$bouts$d)),
      daily = max(c(0, res$daily$d)), features = max(c(0, res$features$d))
    ), 3))
    fd = res$features$d
    if (length(fd)) {
      cat("  largest metric differences:",
          paste(names(sort(fd, decreasing = TRUE))[1:min(3, length(fd))],
                collapse = ", "), "\n")
    }
    if (length(problems)) {
      message("verify ", id, " FAILED:\n- ", paste(problems, collapse = "\n- "))
      all_problems = c(all_problems, paste(id, problems))
    } else {
      cat("verify", id, ": all checks passed (tolerance", tol, ")\n")
    }
  }
  if (length(all_problems)) {
    stop(length(all_problems), " verification check(s) failed", call. = FALSE)
  }
}
