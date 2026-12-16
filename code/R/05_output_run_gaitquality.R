# ElderNet gait quality and DLGI person-level metrics for one fold of the
# cohort made by 00_gaitquality_cohort.R, with the paper's ("dlgi") settings.
# Writes one .rds per participant (the full gaitquality() result, including
# participants that fail wear-time validation, whose $info says why); a
# participant with an .rds is skipped, so failed array tasks can be resubmitted.
# Run in its own R session: it must not share reticulate with stepcount.
library(dplyr)
# PyTorch 2.11+ wheels on PyPI use CUDA 13, which has no kernels for Volta
# (compute capability 7.0: JHPCE's Titan V, V100 and V100S). torch 2.10 uses
# CUDA 12.8 and runs on every JHPCE GPU type. Set before library(gaitquality),
# the same in every script, so they all share one Python environment.
options(gaitquality.torch = "torch==2.10.*")
library(gaitquality)
source(here::here("code", "R", "utils.R"))

cohort = readr::read_csv(here::here("data", "gaitquality", "cohort.csv.gz"),
                         col_types = readr::cols(id = "c", .default = "?"))
ifold = get_fold()
if (!all(is.na(ifold))) {
  cohort = cohort %>% filter(fold %in% ifold)
}
todo = cohort %>% filter(!file.exists(gaitquality_file))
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
  # device NULL: the GPU when there is one, else the CPU
  models = gq_load_models(settings = "dlgi", download = FALSE)
}

for (i in seq_len(nrow(todo))) {
  idf = todo[i, ]
  cat(sprintf("[%s] %d of %d: %s\n", format(Sys.time()), i, nrow(todo),
              idf$csv_file))
  if (idf$all_zero || !file.exists(idf$csv_file)) {
    message("skipped: ", if (idf$all_zero) "all-zero data" else "no CSV")
    next
  }
  t0 = Sys.time()
  out = try(gaitquality(
    idf$csv_file,
    settings = "dlgi",
    models = models,
    sample_rate = 80,
    csv_txyz = "HEADER_TIMESTAMP,X,Y,Z",
    verbose = TRUE
  ))
  if (inherits(out, "try-error")) {
    errfile = sub("\\.rds$", ".error.txt", idf$gaitquality_file)
    dir.create(dirname(errfile), showWarnings = FALSE, recursive = TRUE)
    writeLines(as.character(out), errfile)
    next
  }
  out$info$ElapsedMinutes = as.numeric(difftime(Sys.time(), t0,
                                                units = "mins"))
  dir.create(dirname(idf$gaitquality_file), showWarnings = FALSE,
             recursive = TRUE)
  saveRDS(out, idf$gaitquality_file)
  rm(out)
  gc()
}
