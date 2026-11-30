"""Per-paper reports for the web UI.

The report JSON files (one per paper, written by the export stage) hold the assessment. The
bibliographic fields (title, authors, DOI, abstract) are read from the masterlist rather than
copied into the report files, so each value is stored once.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

EID_PATTERN = re.compile(r"^[A-Za-z0-9._\-]+$")
BIBLIOGRAPHY = {"title": "Title", "authors": "Authors", "doi": "DOI", "abstract": "Abstract"}
CHIP_LIMIT = 60  # short scalar fields of a report are shown as chips on its card


def list_reports(root: Path, directory: str) -> list[str]:
    """EIDs with a report file in the report directory, sorted."""
    folder = root / directory
    if not folder.is_dir():
        return []
    return sorted(p.stem for p in folder.glob("*.json") if EID_PATTERN.match(p.stem))


def load_report(root: Path, directory: str, eid: str) -> dict[str, Any] | None:
    """The report of one paper, or None if there is none (or the EID is not a plain name)."""
    if not EID_PATTERN.match(eid):
        return None
    path = root / directory / f"{eid}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def bibliography(df: pd.DataFrame, eid: str) -> dict[str, str]:
    """Title, authors, DOI and abstract of a paper, from the masterlist (empty strings if not found)."""
    empty = {key: "" for key in BIBLIOGRAPHY}
    if "EID" not in df.columns:
        return empty
    rows = df[df["EID"].str.strip() == eid]
    if rows.empty:
        return empty
    row = rows.iloc[0]
    return {key: str(row.get(column, "") or "").strip() for key, column in BIBLIOGRAPHY.items()}


def card(root: Path, directory: str, df: pd.DataFrame, eid: str) -> dict[str, Any]:
    """What a card shows: the bibliographic fields, and the short scalar fields of the report as chips."""
    report = load_report(root, directory, eid) or {}
    chips = [(key.replace("_", " "), str(value)) for key, value in report.items()
             if isinstance(value, (str, int, float, bool)) and value is not None and len(str(value)) <= CHIP_LIMIT]
    return {"eid": eid, **bibliography(df, eid), "chips": chips}
