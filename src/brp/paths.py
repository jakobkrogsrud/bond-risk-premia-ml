"""Project paths. Everything is resolved relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA_RAW = ROOT / "data" / "raw"
DATA_MANUAL = DATA_RAW / "manual"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FORECASTS = OUTPUTS / "forecasts"
TABLES = OUTPUTS / "tables"
FIGURES = OUTPUTS / "figures"

for _p in (DATA_RAW, DATA_MANUAL, DATA_PROCESSED, FORECASTS, TABLES, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
