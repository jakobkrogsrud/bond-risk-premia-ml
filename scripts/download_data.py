"""Download the public data sets and record SHA-256 checksums.

All public endpoints:
  * Liu & Wu (2021) monthly zero-coupon yields (Google Sheets export of the authors' file)
  * FRED-MD: current file + all historical monthly vintages 1999-08..2025-12 (St. Louis Fed)
  * NBER recession indicator USREC (FRED)
  * Gurkaynak-Sack-Wright yield curve (Federal Reserve)
  * Bundesbank Svensson zero-coupon yields (Bundesbank statistics API)

Existing files are kept (data are revised over time; the checksum file documents exactly
which snapshot produced the reported results). Use --refresh to re-download.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests  # noqa: E402

from brp.paths import DATA_MANUAL, DATA_RAW  # noqa: E402

BBK = "https://api.statistiken.bundesbank.de/rest/download/BBSIS/{key}?format=csv&lang=en"
SOURCES = {
    "LW_monthly.xlsx": "https://docs.google.com/spreadsheets/d/1-wmStGZHLx55dSYi3gQK2vb3F8dMw_Nb/"
                       "export?format=xlsx",
    "USREC.csv": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=USREC",
    "feds200628.csv": "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
}
FREDMD = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md"
SOURCES["fredmd_current.csv"] = f"{FREDMD}/monthly/current.csv"
SOURCES["fredmd_vintages_2015_2025.zip"] = (
    f"{FREDMD}/historical-vintages-of-fred-md-2015-01-to-2025-12.zip")
SOURCES["fredmd_vintages_1999_2014.zip"] = f"{FREDMD}/historical_fred-md.zip"
# Bundesbank: month-end Svensson zero yields on listed Federal securities, 1..10 years
for n in range(1, 11):
    SOURCES[f"bbk_zero_{n}y.csv"] = BBK.format(
        key=f"M.I.ZST.ZI.EUR.S1311.B.A604.R{n:02d}XX.R.A.A._Z._Z.A")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    for name, url in SOURCES.items():
        p = DATA_RAW / name
        if p.exists() and not a.refresh:
            continue
        print("downloading", name, flush=True)
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        p.write_bytes(r.content)
    vint = DATA_RAW / "fredmd_vintages"
    if not all((vint / f).exists() for f in ("1999-08.csv", "2019-02.csv", "2025-12.csv")):
        vint.mkdir(exist_ok=True)
        for z in ("fredmd_vintages_2015_2025.zip", "fredmd_vintages_1999_2014.zip"):
            with zipfile.ZipFile(DATA_RAW / z) as zf:
                for member in zf.namelist():  # flatten; keep only YYYY-MM.csv files
                    name = Path(member).name
                    m = re.search(r"(\d{4})(?:-|m)(\d{2})\.csv$", name)  # 2019-02 / FRED-MD_2024m03
                    if m:
                        (vint / f"{m[1]}-{m[2]}.csv").write_bytes(zf.read(member))
    lines = [f"{sha256(p)}  {p.relative_to(DATA_RAW).as_posix()}"
             for p in sorted(DATA_RAW.glob("*")) if p.is_file() and p.suffix in (".csv", ".xlsx",
                                                                                  ".zip")]
    (DATA_RAW / "checksums.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _ = DATA_MANUAL


if __name__ == "__main__":
    main()
