# ElderNet gait quality and DLGI person-level metrics for one fold of the
# cohort made by 00_gaitquality_cohort.R, with the paper's ("dlgi") settings.
# Writes, per participant (see gaitquality_provenance.R):
#   <id>.rds          the full gaitquality() result, including participants
#                     that fail wear-time validation, whose $info says why
#   <id>.summary.rds  info, settings, features, provenance and the md5 of
#                     <id>.rds; written last
#   <id>.error.rds/.txt  when gaitquality() fails, with the provenance
# A participant with a summary is skipped (also one finished by another job
# while this one runs), so failed array tasks can be resubmitted, and a slow
# fold can be split: GQ_FOLD=<fold> GQ_SPLIT_N=<n> with --array=1-<n>. The run stops if existing results were made under different
# versions or settings, unless GQ_ALLOW_MIXED=1.
# Run in its own R session: it must not share reticulate with stepcount.
library(dplyr)
# One thread per CPU Slurm gave the job (--cpus-per-task; 1 if unset).
# Otherwise torch, numpy and BLAS start one thread per core on the whole node,
# and those threads compete for the job's cores. Set before Python starts.
# Not part of the provenance key: the thread count doesn't change results.
n_threads = as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "1"))
if (is.na(n_threads) || n_threads < 1) n_threads = 1L
Sys.setenv(OMP_NUM_THREADS = n_threads, MKL_NUM_THREADS = n_threads,
           OPENBLAS_NUM_THREADS = n_threads, NUMEXPR_NUM_THREADS = n_threads)
# PyTorch 2.11+ wheels on PyPI use CUDA 13, which has no kernels for Volta
# (compute capability 7.0: JHPCE's Titan V, V100 and V100S). torch 2.10 uses
# CUDA 12.8 and runs on every JHPCE GPU type. Set before library(gaitquality),
# the same in every script, so they all share one Python environment.
options(gaitquality.torch = "torch==2.10.*")
library(gaitquality)
source(here::here("code", "R", "utils.R"))
source(here::here("code", "R", "gaitquality_provenance.R"))

# the arguments given to gaitquality() for everyone; part of the provenance
gq_args = list(
  settings = "dlgi",
  sample_rate = 80,
  csv_txyz = "HEADER_TIMESTAMP,X,Y,Z"
)

cohort = readr::read_csv(here::here("data", "gaitquality", "cohort.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
cohort$summary_file = summary_file(cohort$gaitquality_file)
# Split one fold across several jobs: GQ_FOLD=<fold> GQ_SPLIT_N=<n> with
# --array=1-<n>; task k runs every n-th participant still to do, from the k-th.
split_n = as.integer(Sys.getenv("GQ_SPLIT_N", "0"))
if (nzchar(Sys.getenv("GQ_FOLD"))) {
  ifold = as.numeric(Sys.getenv("GQ_FOLD"))
  cat("fold from GQ_FOLD:", ifold, "\n")
} else {
  ifold = get_fold()
}
all_cohort = cohort
if (!all(is.na(ifold))) {
  cohort = cohort %>% filter(fold %in% ifold)
}
todo = cohort %>% filter(!file.exists(summary_file))
if (!is.na(split_n) && split_n > 1) {
  k = as.integer(Sys.getenv("SLURM_ARRAY_TASK_ID"))
  stopifnot(!is.na(k), k >= 1, k <= split_n)
  todo = todo[(seq_len(nrow(todo)) - 1) %% split_n == k - 1, ]
  cat("split", k, "of", split_n, "\n")
}
cat(nrow(todo), "of", nrow(cohort), "participants to run in this fold\n")
print(gaitquality_versions())

if (nrow(todo) > 0) {
  # Slurm sets CUDA_VISIBLE_DEVICES only when the job was given a GPU
  # (--gres=gpu:1 or --gpus=1); --partition=gpu alone does not give one.
  # If a GPU was given, make sure torch can run on it, rather than quietly
  # falling back to the CPU: a torch build without kernels for an old GPU
  # fails only when the first kernel is launched.
  gpu_given = nzchar(Sys.getenv("CUDA_VISIBLE_DEVICES"))
  torch = reticulate::import("torch")
  torch$set_num_threads(n_threads)
  cat("threads:", torch$get_num_threads(), "| ")
  cat("CUDA_VISIBLE_DEVICES:", Sys.getenv("CUDA_VISIBLE_DEVICES"),
      "| torch", torch$`__version__`, "built for CUDA",
      format(torch$version$cuda), "\n")
  if (gpu_given) {
    ok = try({
      if (!torch$cuda$is_available()) stop("torch$cuda$is_available() is FALSE")
      x = torch$ones(10L, device = "cuda")
      stopifnot(reticulate::py_to_r(x$sum()$item()) == 10)
      cat("GPU:", torch$cuda$get_device_name(0L), "| compute capability",
          paste(unlist(torch$cuda$get_device_capability(0L)), collapse = "."),
          "\n")
    })
    if (inherits(ok, "try-error")) {
      stop("A GPU was allocated but torch cannot use it; see the error above")
    }
  }

  # versions, weights and settings of this run, checked against every
  # existing result in the cohort (not only this fold)
  prov = gq_provenance(torch, gq_args)
  cat("provenance key:", prov$key_hash, "\n")
  check_versions(all_cohort$summary_file, prov,
                 allow_mixed = identical(Sys.getenv("GQ_ALLOW_MIXED"), "1"))

  # device NULL: the GPU when there is one, else the CPU
  models = gq_load_models(settings = gq_args$settings, download = FALSE)
}

for (i in seq_len(nrow(todo))) {
  idf = todo[i, ]
  cat(sprintf("[%s] %d of %d: %s\n", format(Sys.time()), i, nrow(todo),
              idf$csv_file))
  if (file.exists(idf$summary_file)) {
    message("done meanwhile by another job: skipped")
    next
  }
  if (idf$all_zero || !file.exists(idf$csv_file)) {
    message("skipped: ", if (idf$all_zero) "all-zero data" else "no CSV")
    next
  }
  dir.create(dirname(idf$gaitquality_file), showWarnings = FALSE,
             recursive = TRUE)
  t0 = Sys.time()
  out = try(do.call(gaitquality, c(
    list(idf$csv_file, models = models, verbose = TRUE), gq_args)))
  if (inherits(out, "try-error")) {
    writeLines(as.character(out), error_file(idf$gaitquality_file, "txt"))
    saveRDS(list(error = as.character(out), provenance = prov),
            error_file(idf$gaitquality_file))
    next
  }
  out$info$ElapsedMinutes = as.numeric(difftime(Sys.time(), t0,
                                                units = "mins"))
  out$provenance = prov
  saveRDS(out, idf$gaitquality_file)
  # the summary last: its existence means the full result is complete
  saveRDS(list(id = idf$id, version = idf$version,
               info = out$info, settings = out$settings,
               features = out$features, provenance = prov,
               full_md5 = unname(tools::md5sum(idf$gaitquality_file)),
               full_size = file.size(idf$gaitquality_file)),
          idf$summary_file)
  unlink(c(error_file(idf$gaitquality_file),
           error_file(idf$gaitquality_file, "txt")))
  rm(out)
  gc()
}
