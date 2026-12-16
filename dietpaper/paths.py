"""Path resolution for public source data, figure outputs, and optional DUA inputs."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DATA_DIR = REPO_ROOT / "source_data"
SUPP_TABLES_DIR = SOURCE_DATA_DIR / "supplementary_tables"
DEFAULT_OUTPUTS_DIR = REPO_ROOT / "outputs"
DEFAULT_FIGURES_DIR = DEFAULT_OUTPUTS_DIR / "figures"


def source_data_path(filename: str) -> Path:
    """Return the path to a public aggregate CSV or table inside `source_data/`."""
    path = SOURCE_DATA_DIR / filename
    if path.exists():
        return path
    supp_path = SUPP_TABLES_DIR / filename
    if supp_path.exists():
        return supp_path
    raise FileNotFoundError(f"Source-data file not found in {SOURCE_DATA_DIR}: {filename}")


def figure_output_dir(out_dir: str | Path | None = None) -> Path:
    """Return (and create) the output directory for rendered figures."""
    if out_dir is not None:
        target = Path(out_dir)
    elif os.environ.get("DIETPAPER_FIGURES_DIR"):
        target = Path(os.environ["DIETPAPER_FIGURES_DIR"])
    else:
        target = DEFAULT_FIGURES_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def levels_db_path() -> Path:
    """Return the local study DuckDB path from `LEVELS_DB` (authorized DUA access only)."""
    raw = os.environ.get("LEVELS_DB", "").strip()
    if not raw:
        raise RuntimeError(
            "Participant-level model fitting requires authorized access to the study database.\n"
            "Set LEVELS_DB=/path/to/study.duckdb, or run `python run_all.py --stage draw` to\n"
            "redraw all figures from the public aggregate CSVs in source_data/."
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"LEVELS_DB does not exist: {path}")
    return path


def levels_inputs_dir() -> Path:
    """Return the local derived participant inputs directory (authorized DUA access only)."""
    raw = os.environ.get("LEVELS_INPUTS_DIR", "").strip()
    target = Path(raw).expanduser().resolve() if raw else (REPO_ROOT / "data" / "inputs")
    if not target.is_dir():
        raise FileNotFoundError(
            f"Derived participant inputs directory not found: {target}\n"
            "Stage 1 inputs require authorized access to the restricted study database.\n"
            "Public users can run `python run_all.py --stage draw` and `python run_all.py --stage demo`."
        )
    return target
