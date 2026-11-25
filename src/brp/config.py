"""Sample definitions and run settings (single source of truth for all scripts)."""

from brp.paths import DATA_RAW

LW_FILE = DATA_RAW / "LW_monthly.xlsx"

# Replication sample (paper: 1971:08-2018:12). Rows are forecast origins; the last origin's
# 12-month target is realised in 2018:12. First OOS origin = authors' OOS_Start.
REPLICATION = {"start": "1971-08", "end_origin": "2017-12", "oos_start": "1989-01-31"}

# Extension: same start, origins until the last month whose target is realised in the data.
EXTENSION = {"start": "1971-08", "end_origin": "2024-12", "oos_start": "1989-01-31",
             "post_pub_start": "2018-01-31"}  # origins >= 2018-01 => targets realised from 2019

# German Bunds (Bundesbank, from 1972:09). Same ~17-year initial window as the US design;
# last origin = last month whose 12-month return is realised in the data (2026:10).
BUNDS = {"start": "1972-09", "end_origin": "2025-10", "oos_start": "1990-01-31"}

HYPER_EVERY = 48  # authors' HyperFreq = 4*12

# Reduced settings for a quick end-to-end check (--fast): never used for reported results.
FAST = {"n_members": 8, "n_avg": 2, "epochs": 60, "oos_stride": 12}
