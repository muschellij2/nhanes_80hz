# Determine which ActiGraph idle sleep mode strategy the device firmware used.
#
# Two strategies are seen with idle sleep mode enabled:
#   * "sleep_until_motion" - the device records nothing until motion wakes it
#     (e.g., GT3X+ firmware >= 2.3.0). In the .gt3x file there are no
#     ACTIVITY records (gaps in `missingness`); in exported data (ActiLife,
#     NHANES) every sample of an idle second holds the same value.
#     NHANES PAXAISMM = 4800 for a fully idle minute at 80Hz.
#   * "per_second_check" - the device wakes every second to check for
#     movement and takes one real sample (e.g., GT3X+ firmware <= 2.2.0). In
#     exported data the first sample_rate - 1 samples of each idle second hold
#     the same value and the last sample is a fresh reading; the next second
#     goes back to the held value. NHANES PAXAISMM = 4799 for an idle minute.
# The held value can be the last sample before sleep or 0 (zero imputation);
# the checks below do not depend on it.

# Overall strategy: the dominant one if it has at least `min_prop` of the idle
# seconds, otherwise "mixed"
summarise_idle_strategy = function(amount, min_prop = 0.95) {
  total = sum(amount)
  if (total == 0) {
    return(list(strategy = "none", dominant = NA_character_,
                prop = NA_real_, amount = amount))
  }
  dominant = names(which.max(amount))
  prop = max(amount) / total
  strategy = if (prop >= min_prop) dominant else "mixed"
  list(strategy = strategy, dominant = dominant, prop = prop, amount = amount)
}

# Drop runs of TRUE in a logical vector that are shorter than `min_len`
drop_short_runs = function(x, min_len) {
  if (min_len <= 1) return(x)
  r = rle(x)
  r$values[r$values & r$lengths < min_len] = FALSE
  inverse.rle(r)
}

# Samples with valid timestamps: finite and, when read.gt3x attributes are
# available, within a day of the recording (start time to the last sample or
# download time). Some files have junk records (e.g., a first record stamped
# 2106), which would otherwise make the per-second grid billions long.
valid_time = function(x, tt) {
  ok = is.finite(tt)
  num = function(v) {
    v = suppressWarnings(as.numeric(v))
    v[is.finite(v)]
  }
  lo = num(attr(x, "start_time"))
  hd = attr(x, "header")
  hi = c(num(attr(x, "last_sample_time")),
         if (!is.null(hd)) num(hd[["Download Date"]]))
  if (length(lo) > 0) {
    lo = lo[1]
    ok = ok & tt >= lo - 86400
    hi = hi[hi > lo]
  }
  if (length(hi) > 0) ok = ok & tt <= max(hi) + 86400
  if (any(!ok)) {
    warning(sum(!ok), " samples with timestamps outside the recording ",
            "were dropped", call. = FALSE)
  }
  ok
}


#' Determine the Idle Sleep Mode Strategy from `read.gt3x()` Output
#'
#' Checks every second of the recording. Seconds with no ACTIVITY record
#' (from the `missingness` attribute, so this works with or without
#' `imputeZeroes`) indicate `sleep_until_motion`. Seconds with a record that
#' has fewer than `sample_rate` samples (the once-per-second movement check)
#' indicate `per_second_check`.
#'
#' @param x An `activity` matrix or `activity_df` from `read.gt3x()`, sorted
#'   by time.
#' @param sample_rate Samples per second. Defaults to `attr(x, "sample_rate")`.
#' @param min_run_seconds Minimum number of consecutive short-record seconds
#'   to count as `per_second_check`.
#' @param min_prop Minimum proportion of idle seconds the dominant strategy
#'   needs to be reported as the `strategy`; otherwise `"mixed"`.
#'
#' @return A list with `strategy` (`"none"`, `"sleep_until_motion"`,
#'   `"per_second_check"`, or `"mixed"`), `dominant`, `prop` (dominant share
#'   of idle seconds), `amount` (seconds of each), and `seconds`, a
#'   `data.frame` with one row per second: `time`,
#'   `n_samples`, and `type` (`"recorded"`, `"no_record"`, `"check"`).
#' Old-format files (`activity.bin`, e.g., GT3X+ as used in NHANES) have no
#' timestamps or `missingness`; the device writes the held samples itself, so
#' these are passed to [detect_idle_sleep_strategy()].
#'
#' @note The final `missingness` entry (last record to the last sample time,
#'   e.g., while docked) is excluded. 1-byte USB connection records also show
#'   up as single seconds in `missingness`.
#' @export
idle_sleep_strategy = function(x, sample_rate = NULL, min_run_seconds = 2L,
                               min_prop = 0.95) {
  miss = attr(x, "missingness")
  if (is.null(sample_rate)) sample_rate = attr(x, "sample_rate")
  if (inherits(x, "activity") && !is.data.frame(x)) {
    x = as.data.frame(x)
  }
  # Old format (activity.bin) has no timestamps: the device writes the held
  # samples itself, so there is no missingness and the raw data check is used
  if (isTRUE(attr(x, "old_version")) || is.null(miss)) {
    return(detect_idle_sleep_strategy(
      x, sample_rate = sample_rate,
      min_run_seconds = min_run_seconds, min_prop = min_prop
    ))
  }
  stopifnot(!is.null(sample_rate), "time" %in% names(x))
  sample_rate = as.numeric(sample_rate)
  tt = as.numeric(x$time)
  tt = tt[valid_time(x, tt)]
  tz = attr(x$time, "tzone")
  if (is.null(tz)) tz = "UTC"

  # small epsilon guards against floating point (e.g., 9.9999999 -> 9)
  sec = floor(tt + 1e-6)
  all_secs = seq(min(sec), max(sec))
  n_sec = length(all_secs)
  n_samples = tabulate(match(sec, all_secs), n_sec)

  # Seconds with no ACTIVITY record
  no_record = n_samples == 0
  if (!is.null(miss)) {
    if (!is.data.frame(miss)) {
      miss = data.frame(time = as.numeric(names(miss)), n_missing = unname(miss))
    }
    miss = miss[miss$n_missing > 0, , drop = FALSE]
    start = as.numeric(miss$time)
    n_miss_sec = ceiling(miss$n_missing / sample_rate)
    end_of_recording = start + n_miss_sec >= max(tt) - 1e-6 &
      start == max(start)
    start = start[!end_of_recording]
    n_miss_sec = n_miss_sec[!end_of_recording]
    miss_sec = unlist(
      lapply(seq_along(start), function(i) start[i] + seq_len(n_miss_sec[i]) - 1),
      use.names = FALSE
    )
    no_record = logical(n_sec)
    no_record[stats::na.omit(match(miss_sec, all_secs))] = TRUE
  }

  # Records with fewer samples than the sample rate: the per-second check.
  # The first and last seconds can be partial, so they are not counted.
  check = !no_record & n_samples > 0 & n_samples < sample_rate
  check[c(1, n_sec)] = FALSE
  check = drop_short_runs(check, min_run_seconds)

  type = rep("recorded", n_sec)
  type[no_record] = "no_record"
  type[check] = "check"

  seconds = data.frame(
    time = as.POSIXct(all_secs, origin = "1970-01-01", tz = tz),
    n_samples = n_samples,
    type = type,
    stringsAsFactors = FALSE
  )
  out = summarise_idle_strategy(c(
    sleep_until_motion = sum(no_record),
    per_second_check = sum(check)
  ), min_prop = min_prop)
  out$sample_rate = sample_rate
  out$seconds = seconds
  out
}


#' Determine the Idle Sleep Mode Strategy from Raw Data
#'
#' For raw data where idle sleep has been filled in (ActiLife CSV exports,
#' NHANES 80Hz files, `read.gt3x()` with `imputeZeroes = TRUE` or
#' `fill_zeros()`) or left as gaps. Each second is classified as:
#' * `"held"`: every sample equals the held value (`sleep_until_motion`)
#' * `"check"`: the first `sample_rate - 1` samples equal the held value and
#'   the last is a fresh reading (`per_second_check`); with unfilled gaps, a
#'   second with only 1 sample
#' * `"no_samples"`: no samples in the second (`sleep_until_motion`, unfilled)
#' * `"active"`: anything else
#' A `held` second must have the same first sample as a neighboring second
#' (the held value persists) and be in a run of at least `min_run_seconds`
#' idle seconds. A `check` second can be on its own: with firmware 2.1.0 on a
#' still device, the check reading often wakes the device, giving a single
#' check second every ~11 seconds. An idle run reaching the end of the
#' recording is not counted. Each idle bout (consecutive idle seconds) is
#' assigned `per_second_check` if most of its seconds are `check`, otherwise
#' `sleep_until_motion` (whose wake-up second can look like a check).
#'
#' @param data A `data.frame` with X, Y, Z and a time column, sorted by time.
#' @param time_col Name of the time column. Defaults to the first of
#'   `time`, `HEADER_TIMESTAMP`, `timestamp` found in `data`.
#' @param sample_rate Samples per second; estimated from timestamps if `NULL`.
#' @param min_run_seconds Minimum consecutive idle seconds to count.
#' @param min_prop Minimum proportion of idle seconds the dominant strategy
#'   needs to be reported as the `strategy`; otherwise `"mixed"`.
#'
#' @return A list with `strategy` (`"none"`, `"sleep_until_motion"`,
#'   `"per_second_check"`, or `"mixed"`), `dominant`, `prop` (dominant share
#'   of idle seconds), `amount` (seconds of each), and `seconds`, a `data.frame` with `time`, `n_samples`, `type`.
#' @export
detect_idle_sleep_strategy = function(
    data,
    time_col = NULL,
    sample_rate = NULL,
    min_run_seconds = 2L,
    min_prop = 0.95) {
  if (inherits(data, "activity") && !is.data.frame(data)) {
    if (is.null(sample_rate)) sample_rate = attr(data, "sample_rate")
    data = as.data.frame(data)
  }
  if (is.null(time_col)) {
    time_col = intersect(c("time", "HEADER_TIMESTAMP", "timestamp"), names(data))[1]
  }
  stopifnot(!is.na(time_col), all(c("X", "Y", "Z") %in% names(data)))
  tt = as.numeric(data[[time_col]])
  ok = valid_time(data, tt)
  tt = tt[ok]
  n = length(tt)
  if (is.null(sample_rate)) {
    sample_rate = round(1 / stats::median(diff(tt)))
  }
  sample_rate = as.numeric(sample_rate)
  tz = attr(data[[time_col]], "tzone")
  if (is.null(tz)) tz = "UTC"

  X = data$X[ok]
  Y = data$Y[ok]
  Z = data$Z[ok]
  same = c(FALSE, X[-1] == X[-n] & Y[-1] == Y[-n] & Z[-1] == Z[-n])
  same[is.na(same)] = FALSE

  sec = floor(tt + 1e-6)
  all_secs = seq(min(sec), max(sec))
  n_sec = length(all_secs)
  g = match(sec, all_secs)
  n_samples = tabulate(g, n_sec)
  first = !duplicated(g)
  last = !duplicated(g, fromLast = TRUE)
  middle = !first & !last

  # samples 2..(n-1) all equal to the previous sample
  n_same_middle = tabulate(g[same & middle], n_sec)
  middle_constant = n_samples >= 3 & n_same_middle == n_samples - 2
  last_same = logical(n_sec)
  last_same[g[last]] = same[last]

  # does the held value persist across seconds? compare first samples
  fi = integer(n_sec)
  fi[g[first]] = which(first)
  fi[fi == 0] = NA
  first_eq = function(a, b) {
    out = X[a] == X[b] & Y[a] == Y[b] & Z[a] == Z[b]
    out[is.na(out)] = FALSE
    out
  }
  held_prev = c(FALSE, first_eq(fi[-1], fi[-n_sec]))
  held_next = c(held_prev[-1], FALSE)
  persists = held_prev | held_next

  first_same = logical(n_sec)
  first_same[g[first]] = same[first]

  held = middle_constant & last_same & persists
  # The held value either continues from the previous sample (a single
  # check, e.g., a still device whose check reading wakes it up) or matches
  # the previous second's held value (consecutive checks, as in NHANES)
  check = middle_constant & !last_same & (persists | first_same)
  no_samples = n_samples == 0
  # unfilled per-second check: a single sample in the second
  check = check | (n_samples == 1)
  check[c(1, n_sec)] = FALSE

  # held/no-sample runs need min_run_seconds; a check second is specific
  # enough on its own (sample_rate - 1 identical samples, then a new value)
  idle = drop_short_runs(held | no_samples, min_run_seconds)
  # an idle run that reaches the end of the recording (e.g., padding after
  # the last sample) is not counted
  r = rle(idle | check)
  if (r$values[length(r$values)]) {
    r$values[length(r$values)] = FALSE
    keep = inverse.rle(r)
    idle = idle & keep
    check = check & keep
  }
  type = rep("active", n_sec)
  type[idle & held] = "held"
  type[idle & no_samples] = "no_samples"
  type[check] = "check"

  # Classify each idle bout (consecutive non-active seconds) by its majority:
  # with sleep_until_motion, the wake-up second can look like a check (held
  # samples, then motion on the last sample)
  is_idle = type != "active"
  bout = cumsum(c(TRUE, is_idle[-1] != is_idle[-n_sec]))
  n_check_bout = tapply(type == "check", bout, sum)[as.character(bout)]
  n_idle_bout = tapply(is_idle, bout, sum)[as.character(bout)]
  strategy = rep(NA_character_, n_sec)
  strategy[is_idle] = ifelse(
    n_check_bout[is_idle] > n_idle_bout[is_idle] / 2,
    "per_second_check", "sleep_until_motion"
  )

  seconds = data.frame(
    time = as.POSIXct(all_secs, origin = "1970-01-01", tz = tz),
    n_samples = n_samples,
    type = type,
    strategy = strategy,
    stringsAsFactors = FALSE
  )
  out = summarise_idle_strategy(c(
    sleep_until_motion = sum(strategy == "sleep_until_motion", na.rm = TRUE),
    per_second_check = sum(strategy == "per_second_check", na.rm = TRUE)
  ), min_prop = min_prop)
  out$sample_rate = sample_rate
  out$seconds = seconds
  out
}
