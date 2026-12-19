# Data

- `tles/`: TLE snapshots (gitignored). Download the Starlink group from
  CelesTrak (https://celestrak.org) as a 3-line `.txt` file, save it as
  `tles/starlink_YYYYMMDD.txt`, and note the download date: TLEs go stale
  within days, so pin one snapshot per experiment run.
- City list and populations live in `configs/cities.csv` (populations are
  approximate, used only for the E6 gravity traffic model).
