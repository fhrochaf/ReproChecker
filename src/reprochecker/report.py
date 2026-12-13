"""Per-paper reports: one JSON file per paper, assembled from the masterlist columns.

What a report holds is set by the `report` section of definitions.yaml. Each section
names the masterlist column it is read from and the model that validates it, so nothing
here depends on the domain.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import TypeAdapter

from .definitions import LIST_RE, Definitions, JoinDef, SectionDef


def _adapter(defs: Definitions, ref: str) -> TypeAdapter:
    m = LIST_RE.match(ref.strip())
    if m:
        return TypeAdapter(list[defs.models[m.group(1)]])
    return TypeAdapter(defs.models[ref.strip()])


def _validated(defs: Definitions, ref: str, data: Any) -> Any:
    """`data` checked against the model `ref` (a model or list[model]); returned as plain JSON data."""
    adapter = _adapter(defs, ref)
    return adapter.dump_python(adapter.validate_python(data), mode="json")


def _cell(row: pd.Series, column: str) -> Any:
    value = row.get(column)
    if not isinstance(value, str) or not value.strip():
        return None
    return json.loads(value)


def _joined(defs: Definitions, join: JoinDef, row: pd.Series, value: list[dict]) -> list[dict]:
    """`value` with the items of the join's list added, matched by key."""
    other = _cell(row, join.source)
    if join.path:
        other = (other or {}).get(join.path)
    by_key = {item[join.key]: item for item in _validated(defs, join.model, other or [])}
    out = []
    for item in value:
        found = {k: v for k, v in by_key.get(item[join.key], {}).items() if k != join.key}
        out.append({**item, join.into: found or None} if join.into else {**item, **found})
    return out


def _section(defs: Definitions, sec: SectionDef, row: pd.Series) -> Any:
    raw = _cell(row, sec.source)
    if raw is None:
        return None
    value = _validated(defs, sec.model, raw)
    for join in sec.joins():
        value = _joined(defs, join, row, value)
    return value


def build_report(defs: Definitions, row: pd.Series) -> dict[str, Any]:
    """The report of one paper. Raises pydantic.ValidationError if a column does not match its model."""
    out: dict[str, Any] = {}
    for name, sec in defs.report.sections.items():
        value = _section(defs, sec, row)
        if isinstance(value, dict):
            value = {sec.rename.get(k, k): v for k, v in value.items() if k not in sec.exclude}
        if sec.spread:
            if isinstance(value, dict):
                out.update(value)
        else:
            out[name] = value
    return out


def write_reports(root: Path, df: pd.DataFrame, defs: Definitions, rows: pd.Series) -> tuple[int, list[str]]:
    """Write one JSON file per selected row into the report directory. Returns (written, EIDs that failed)."""
    if defs.report is None:
        return 0, []
    folder = root / defs.report.directory
    folder.mkdir(parents=True, exist_ok=True)
    written, invalid = 0, []
    for _, row in df[rows].iterrows():
        eid = str(row["EID"]).strip()
        try:
            report = build_report(defs, row)
        except ValueError:  # pydantic.ValidationError is a ValueError
            invalid.append(eid)
            continue
        (folder / f"{eid}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        written += 1
    return written, invalid
