# Provenance for the gaitquality outputs, shared by
# 05_output_run_gaitquality.R, 06_output_gaitquality_dlgi.R and
# 05_check_gaitquality.R.
#
# For each participant 05 writes, from the same result:
#   <id>.rds          the full gaitquality() result, written first
#   <id>.summary.rds  info, settings, features, provenance and the md5/size
#                     of <id>.rds, written last, so a summary means the full
#                     result is complete
#   <id>.error.rds    (and .error.txt) when gaitquality() failed: the error
#                     and the provenance it failed under
# The provenance "key" holds everything that can change the results
# (package, Python module and torch versions, model weights, settings and
# arguments). 05 refuses to mix results made under different keys.

if (!exists("%||%")) `%||%` = function(a, b) if (is.null(a)) b else a

summary_file = function(file) sub("\\.rds$", ".summary.rds", file)
error_file = function(file, ext = "rds") {
  sub("\\.rds$", paste0(".error.", ext), file)
}

# torch: the reticulate module; args: the arguments given to gaitquality()
gq_provenance = function(torch, args) {
  wi = gaitquality::gq_weight_info()
  wfiles = file.path(gaitquality::gq_weights_dir(), wi$file)
  weights_md5 = setNames(
    ifelse(file.exists(wfiles), unname(tools::md5sum(wfiles)), NA_character_),
    wi$model)
  if (!identical(unname(weights_md5), wi$md5)) {
    stop("model weights in ", gaitquality::gq_weights_dir(),
         " do not match the md5s gaitquality expects")
  }
  key = list(
    gaitquality = as.character(utils::packageVersion("gaitquality")),
    python_modules = gaitquality::gaitquality_versions(),
    torch = as.character(torch$`__version__`),
    torch_cuda = format(torch$version$cuda),
    weights_md5 = weights_md5,
    args = args
  )
  list(
    key = key,
    key_hash = digest_key(key),
    R = R.version.string,
    python = as.character(reticulate::py_config()$version),
    device = if (torch$cuda$is_available()) {
      paste("cuda:", torch$cuda$get_device_name(0L))
    } else "cpu",
    host = Sys.info()[["nodename"]],
    slurm_job = Sys.getenv("SLURM_JOB_ID"),
    time = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
  )
}

digest_key = function(key) {
  f = tempfile()
  on.exit(unlink(f))
  # version 2 serialization is stable across R versions
  saveRDS(key, f, version = 2, compress = FALSE)
  unname(tools::md5sum(f))
}

# One row per summary file: id, key_hash and the key's main fields
read_provenance = function(files) {
  files = files[file.exists(files)]
  dplyr::bind_rows(lapply(files, function(f) {
    p = readRDS(f)$provenance
    tibble::tibble(summary_file = f, key_hash = p$key_hash,
                   gaitquality = p$key$gaitquality, torch = p$key$torch,
                   device = p$device, time = p$time)
  }))
}

# Stop if any existing result was made under a different key than `prov`,
# unless allow_mixed
check_versions = function(summary_files, prov, allow_mixed = FALSE) {
  old = read_provenance(summary_files)
  if (nrow(old) == 0) return(invisible(old))
  bad = old[old$key_hash != prov$key_hash, ]
  if (nrow(bad) > 0) {
    tab = dplyr::count(bad, key_hash, gaitquality, torch)
    msg = paste0(
      nrow(bad), " of ", nrow(old), " existing results were made under ",
      "different versions or settings than this run (key ", prov$key_hash,
      ", gaitquality ", prov$key$gaitquality, ", torch ", prov$key$torch,
      "):\n", paste(utils::capture.output(print(tab)), collapse = "\n"),
      "\nRerun everyone (move the old results away), or set ",
      "GQ_ALLOW_MIXED=1 to mix them knowingly.")
    if (allow_mixed) warning(msg, call. = FALSE) else stop(msg, call. = FALSE)
  }
  invisible(old)
}
