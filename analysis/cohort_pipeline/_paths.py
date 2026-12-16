"""Shared path configuration for the Stage 1 Paper 2 input builders (`inputs_build/01..10`).

Configuration precedence:
  1. Environment variables (`LEVELS_DB` / `LEVELS_DUCKDB`, `PAPER1_REPO`, `PAPER1_OUTPUT`, `INPUTS_DIR`, `OUT_DIR`)
  2. Optional local `inputs_build/paths.json` (copy `paths.example.json`; git-ignored)
  3. Repository defaults:
       - `LEVELS_DUCKDB` -> `<repo>/data/levels.duckdb`
       - `INPUTS_DIR`    -> `<repo>/data/inputs`
       - `PAPER1_REPO`   -> sibling `../plc-paper1-cgm` or `../levels-plc-paper1-cgm` or `../levels-cgm-paper-code`

All outputs are participant-level and remain strictly inside `data/inputs/` (git-ignored).
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import duckdb

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent
_CFG_FILE = Path(os.environ.get("P2_PATHS", _HERE / "paths.json"))
_CFG = json.loads(_CFG_FILE.read_text()) if _CFG_FILE.exists() else {}


def _resolve_default_paper1() -> Path | None:
    for name in ("plc-paper1-cgm", "levels-plc-paper1-cgm", "levels-cgm-paper-code"):
        cand = _REPO_ROOT.parent / name
        if cand.exists():
            return cand
    return None


def get(key: str, default: Path | str | None = None) -> Path:
    val = os.environ.get(key) or _CFG.get(key) or default
    if val is None:
        raise SystemExit(
            f"{key} is not set. Export {key}=/path/... or configure {_CFG_FILE} (see paths.example.json)."
        )
    return Path(str(val)).expanduser().resolve()


def levels_duckdb() -> Path:
    env_db = os.environ.get("LEVELS_DB") or os.environ.get("LEVELS_DUCKDB") or _CFG.get("LEVELS_DUCKDB")
    default_db = _REPO_ROOT / "data" / "levels.duckdb"
    db = Path(str(env_db)).expanduser() if env_db else default_db
    if not db.exists():
        raise SystemExit(
            f"Study DuckDB not found at {db}. Run: LEVELS_DB=/path/to/levels.duckdb ./bootstrap.sh"
        )
    return db


def paper1_repo() -> Path:
    return get("PAPER1_REPO", _resolve_default_paper1())


def paper1_output() -> Path:
    return get("PAPER1_OUTPUT", paper1_repo() / "output" / "publication_20260916")


def inputs_dir() -> Path:
    d = get("INPUTS_DIR", _REPO_ROOT / "data" / "inputs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir() -> Path:
    d = get("OUT_DIR", inputs_dir())
    d.mkdir(parents=True, exist_ok=True)
    return d


def inp(name: str) -> Path:
    """Return path of an upstream Stage 1 Paper 2 table (e.g., `paper2_cohort.parquet`)."""
    p = inputs_dir() / name
    if not p.exists():
        raise SystemExit(f"Missing upstream table {p}; run the preceding builder in build_inputs.sh first.")
    return p


def out(name: str) -> Path:
    """Return output path inside `OUT_DIR` (`data/inputs/` by default)."""
    return out_dir() / name


def connect() -> duckdb.DuckDBPyConnection:
    """Open a read-only DuckDB connection to the v2 snapshot with safe memory/thread caps."""
    con = duckdb.connect(str(levels_duckdb()), read_only=True)
    mem = os.environ.get("DUCKDB_MEMORY_LIMIT", _CFG.get("DUCKDB_MEMORY_LIMIT", "4GB"))
    threads = int(os.environ.get("DUCKDB_THREADS", _CFG.get("DUCKDB_THREADS", 4)))
    tmp_dir = os.environ.get("TMPDIR", tempfile.gettempdir())
    con.execute(f"SET memory_limit='{mem}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET temp_directory='{tmp_dir}'")
    return con
