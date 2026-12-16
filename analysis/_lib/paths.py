"""Central path resolution for the Paper 2 analysis and figure pipeline.

Resolves three categories of files without hardcoded machine paths or opaque UUIDs:
  1. Study DuckDB snapshot (`levels_db()`):
       - `LEVELS_DB` or `LEVELS_DUCKDB` environment variable, if set
       - `<repo>/data/levels.duckdb` (created by `./bootstrap.sh`)
  2. Person-level and restricted intermediate inputs (`input_path(filename)`):
       - `LEVELS_INPUTS_DIR/<filename>`, if `LEVELS_INPUTS_DIR` is set
       - `<repo>/data/inputs/<filename>` (populated by `./build_inputs.sh` or `./bootstrap.sh`)
       - `<repo>/data/artifact_cache/<version_id>/<filename>` (legacy cache fallback)
       - `<repo>/audit/**/<filename>` (local restricted classification sheets)
  3. Reviewed aggregate tables (`table_path(filename)`):
       - `<repo>/results/locked/<filename>` (tracked in git; zero participant rows)
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
INPUTS_DIR = DATA_DIR / "inputs"
ARTIFACT_CACHE_DIR = DATA_DIR / "artifact_cache"
LOCKED_DIR = REPO_ROOT / "results" / "locked"
REGEN_DIR = REPO_ROOT / "results" / "regenerated"
LIB_DIR = REPO_ROOT / "lib"

_MANIFEST_BY_VID: dict[str, dict[str, str]] = {}
_MANIFEST_BY_NAME: dict[str, dict[str, str]] = {}
_MANIFEST_PATH = DATA_DIR / "INPUTS_MANIFEST.csv"
if _MANIFEST_PATH.exists():
    with _MANIFEST_PATH.open(newline="") as _f:
        for _row in csv.DictReader(_f):
            _MANIFEST_BY_VID[_row["version_id"]] = _row
            _MANIFEST_BY_NAME[_row["filename"]] = _row


def levels_db(required: bool = True) -> Path | None:
    """Return path to the read-only Levels v2 DuckDB snapshot."""
    env_db = os.environ.get("LEVELS_DB") or os.environ.get("LEVELS_DUCKDB")
    candidates = [Path(env_db).expanduser()] if env_db else [DATA_DIR / "levels.duckdb"]
    for cand in candidates:
        if cand.exists():
            return cand
    if not required:
        return None
    target = candidates[0]
    raise FileNotFoundError(
        f"Study DuckDB database not found at {target}.\n"
        "Link your authorized local copy first:\n"
        "  LEVELS_DB=/path/to/levels.duckdb ./bootstrap.sh"
    )


def input_path(filename: str, required: bool = True) -> Path | None:
    """Resolve a derived person-level or restricted intermediate input by filename."""
    candidates: list[Path] = []
    env_dir = os.environ.get("LEVELS_INPUTS_DIR") or os.environ.get("INPUTS_DIR")
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / filename)
    candidates.append(INPUTS_DIR / filename)

    meta = _MANIFEST_BY_NAME.get(filename)
    if meta:
        candidates.append(ARTIFACT_CACHE_DIR / meta["version_id"] / filename)

    # Check known local audit locations for optional free-text classification files
    candidates.extend([
        REPO_ROOT / "audit" / "classification_check" / filename,
        REPO_ROOT / "audit" / "classification_check" / "label_audit" / filename,
    ])

    for cand in candidates:
        if cand.exists():
            return cand

    if not required:
        return None
    raise FileNotFoundError(
        f"Required input '{filename}' not found in {INPUTS_DIR}.\n"
        "Build person-level inputs from the study DuckDB + Paper 1 outputs via:\n"
        "  ./build_inputs.sh\n"
        "See README.md for details."
    )


def table_path(filename: str, prefer_regenerated: bool = False) -> Path:
    """Resolve an aggregate result or static rule table by filename."""
    if prefer_regenerated and REGEN_DIR.exists():
        matches = [
            p for p in REGEN_DIR.rglob(filename)
            if "_logs" not in p.parts
        ]
        if matches:
            return sorted(matches)[0]
    locked = LOCKED_DIR / filename
    if locked.exists():
        return locked
    raise FileNotFoundError(f"Aggregate table '{filename}' not found in {LOCKED_DIR}.")


def resolve_by_version_id(version_id: str) -> Path:
    """Backwards-compatible resolver mapping legacy artifact UUIDs to clean local paths."""
    if version_id not in _MANIFEST_BY_VID:
        raise KeyError(f"Unknown artifact version_id '{version_id}' (not in data/INPUTS_MANIFEST.csv).")
    filename = _MANIFEST_BY_VID[version_id]["filename"]
    if (LIB_DIR / filename).exists():
        return LIB_DIR / filename
    if (LOCKED_DIR / filename).exists():
        return LOCKED_DIR / filename
    p = input_path(filename, required=True)
    assert p is not None
    return p
