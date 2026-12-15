library(dplyr)
library(readr)
source(here::here("code", "R", "helper_functions.R"))
source(here::here("code", "R", "utils.R"))

df = readRDS(here::here("data", "raw", "all_filenames.rds"))
df = df %>%
  dplyr::filter(file.exists(meta_file))

# PAXHD serial numbers (PAXSENID)
hd = lapply(c("G", "H", "Y"), function(x) {
  readr::read_csv(here::here("data", "raw", paste0("PAXHD_", x, ".csv.gz")),
                  col_types = readr::cols(.default = "c")) %>%
    dplyr::select(id = SEQN, paxhd_serial = PAXSENID)
})
hd = dplyr::bind_rows(hd)

col_types = readr::cols(
  firmware = readr::col_character(),
  serial = readr::col_character(),
  file = readr::col_character(),
  dtime = readr::col_double(),
  have_log = readr::col_logical(),
  date = readr::col_datetime()
)

meta = purrr::map(
  df$meta_file,
  vroom::vroom,
  col_types = col_types,
  progress = FALSE,
  .progress = TRUE
)
names(meta) = df$id
meta = dplyr::bind_rows(meta, .id = "id")

# firmware/serial as written in the sensor file names, e.g.
# GT3XPLUS-AccelerationCalibrated-2x5x0.NEO1G95371876.2000-01-09-...
parts = stringr::str_split_fixed(basename(meta$file), stringr::fixed("."), 3)
meta = meta %>%
  dplyr::mutate(
    file_firmware = stringr::str_replace_all(
      stringr::str_remove(parts[, 1], ".*-"), "x", "."),
    file_serial = parts[, 2]
  )

out = meta %>%
  dplyr::group_by(id) %>%
  dplyr::summarise(
    n_files = dplyr::n(),
    n_firmware = dplyr::n_distinct(firmware),
    n_serial = dplyr::n_distinct(serial),
    firmware_matches_filename = all(firmware == file_firmware),
    serial_matches_filename = all(serial == file_serial),
    firmware = paste(unique(firmware), collapse = ";"),
    serial = paste(unique(serial), collapse = ";"),
    .groups = "drop"
  ) %>%
  dplyr::left_join(df %>% dplyr::select(id, version), by = "id") %>%
  dplyr::left_join(hd, by = "id") %>%
  dplyr::mutate(serial_matches_paxhd = serial == paxhd_serial) %>%
  dplyr::select(id, version, serial, firmware, paxhd_serial,
                serial_matches_paxhd, firmware_matches_filename,
                serial_matches_filename, n_firmware, n_serial, n_files)

print(dplyr::count(out, version, firmware))
print(dplyr::count(out, serial_matches_paxhd, firmware_matches_filename,
                   serial_matches_filename, n_firmware, n_serial))

write_csv_gz(out, here::here("data", "firmware_serial.csv.gz"))
