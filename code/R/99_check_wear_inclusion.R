# Days of >= 95% wear per participant, NHANES 2011-2014, from the NHANES
# minute files in this repo (data/raw_min/PAXMIN_{G,H}.parquet, made by
# 00_convert_paxmin_xpt_to_parquet.R; the .XPT is read if there is no parquet).
# A day (PAXDAYM) counts when it has >= 1368 of 1440 (95%) wear minutes:
# PAXPREDM 1 (wake wear), 2 (sleep wear) or 4 (unknown), and no quality flag
# (PAXFLGSM empty).
# Age from DEMO_G/H (RIDAGEYR; 80 = "80 or older").
# Writes data/raw_min/wear_days_by_seqn.csv.gz: SEQN, age, n_days_wear.
library(dplyr)

MIN_WEAR = 1368L
MIN_DAYS = 3

open_paxmin = function(s) {
  pq = here::here("data", "raw_min", paste0("PAXMIN_", s, ".parquet"))
  cols = c("SEQN", "PAXDAYM", "PAXPREDM", "PAXFLGSM")
  if (file.exists(pq)) {
    arrow::open_dataset(pq) %>% select(all_of(cols))
  } else {
    haven::read_xpt(here::here("data", "raw_min", paste0("PAXMIN_", s, ".XPT")),
                    col_select = all_of(cols))
  }
}

day = bind_rows(lapply(c("G", "H"), function(s) {
  open_paxmin(s) %>%
    mutate(flagged = !is.na(PAXFLGSM) & PAXFLGSM != "",
           wear = PAXPREDM %in% c(1, 2, 4) & !flagged) %>%
    group_by(SEQN, PAXDAYM) %>%
    summarise(wear_min = sum(as.integer(wear)), .groups = "drop") %>%
    collect()
}))

demo = bind_rows(lapply(c("G", "H"), function(s) {
  haven::zap_labels(haven::read_xpt(
    here::here("data", "demographics", paste0("DEMO_", s, ".XPT")),
    col_select = c("SEQN", "RIDAGEYR")))
}))

out = day %>%
  group_by(SEQN) %>%
  summarise(n_days_wear = sum(wear_min >= MIN_WEAR), .groups = "drop") %>%
  left_join(demo, by = "SEQN") %>%
  transmute(SEQN = as.integer(SEQN), age = RIDAGEYR, n_days_wear)
stopifnot(!anyDuplicated(out$SEQN), !anyNA(out$age))

outfile = here::here("data", "raw_min", "wear_days_by_seqn.csv.gz")
readr::write_csv(out, outfile)
cat("wrote", outfile, ":", nrow(out), "participants\n")

# N with >= 3 days of >= 95% wear, by age (80 = "80 or older")
tab = out %>%
  mutate(age_group = cut(age, c(0, 20, 30, 40, 50, 60, 70, 80, Inf),
                         right = FALSE,
                         labels = c("<20", "20-29", "30-39", "40-49", "50-59",
                                    "60-69", "70-79", "80+"))) %>%
  group_by(age_group) %>%
  summarise(n = n(), ge3_wear95 = sum(n_days_wear >= MIN_DAYS),
            pct = round(100 * mean(n_days_wear >= MIN_DAYS), 1),
            .groups = "drop")
adults = tab %>% filter(age_group != "<20")
tab = bind_rows(
  tab,
  summarise(adults, age_group = "Total 20+", n = sum(n),
            ge3_wear95 = sum(ge3_wear95), pct = round(100 * ge3_wear95 / n, 1)),
  summarise(tab, age_group = "Total", n = sum(n),
            ge3_wear95 = sum(ge3_wear95), pct = round(100 * ge3_wear95 / n, 1)))
cat("\n== >= ", MIN_DAYS, " days with >= ", MIN_WEAR,
    " non-flagged wear minutes ==\n", sep = "")
print(as.data.frame(tab), row.names = FALSE)
