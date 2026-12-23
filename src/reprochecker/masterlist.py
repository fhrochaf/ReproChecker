"""`scopus_search.csv`: the run's masterlist.

- Scopus columns use the same names as a Scopus web export, so existing
  scripts and habits keep working (`;`-separated, UTF-8 with BOM for Excel).
- `RC_*` columns are written by the pipeline: a paper that still fails after
  `papers.max_retries_per_paper` is flagged `RC_Status=FAILED` with the stage
  and error, and the run continues with the other papers.
- Human influence: a human correction to a pipeline column `X` goes in a
  column `User_X` next to it (e.g. `Screening_Decision` / `User_Screening_Decision`).
  The pipeline creates each `User_*` column (USER_COLUMNS) empty, right after its pipeline column, when
  the stage first writes that column; stages read `effective_value`, which prefers the human value, and
  the export keeps both.
- Change detection: every per-paper stage stores the `row_fingerprint` of the
  row it consumed. On rerun, `diff_fingerprints` tells it which papers were
  edited/added/removed in the masterlist, so only those are reprocessed.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SEP = ";"
ENCODING = "utf-8-sig"

SCOPUS_COLUMNS = [
    "EID",
    "Authors",
    "Author full names",
    "Author(s) ID",
    "Title",
    "Year",
    "Source title",
    "Volume",
    "Issue",
    "Art. No.",
    "Page start",
    "Page end",
    "Cited by",
    "DOI",
    "Link",
    "Abstract",
    "Author Keywords",
    "Document Type",
    "Open Access",
    "Source",
]
CONTROL_COLUMNS = ["RC_Status", "RC_Failed_Stage", "RC_Error"]
COLUMNS = SCOPUS_COLUMNS + CONTROL_COLUMNS

# Columns whose content downstream stages depend on. Editing any of these
# for a paper marks it as changed.
FINGERPRINT_COLUMNS = ["Title", "Abstract", "DOI", "Year", "Source title", "Author Keywords", "Document Type"]


def read_masterlist(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=SEP, encoding=ENCODING, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    for col in CONTROL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df


class MasterlistLocked(RuntimeError):
    pass


def write_masterlist(df: pd.DataFrame, path: Path, wait_s: float = 30.0) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, sep=SEP, encoding=ENCODING, index=False)
    deadline = time.monotonic() + wait_s
    while True:
        try:
            tmp.replace(path)
            return
        except PermissionError:
            # Typically the file is open in Excel, which locks it on Windows.
            if time.monotonic() > deadline:
                raise MasterlistLocked(
                    f"{path.name} is locked (open in another program?). Close it and continue the run; "
                    f"the latest results are kept in {tmp.name}."
                ) from None
            time.sleep(1.0)


# Columns that only a later stage fills in. Empty, they leave a fingerprint as it was made before the column existed.
OPTIONAL_COLUMNS = frozenset({"Paper_Links"})


def row_fingerprint(row: pd.Series, columns: list[str] | None = None) -> str:
    parts = [" ".join(str(row.get(c, "")).split()) for c in (columns or FINGERPRINT_COLUMNS)
             if c not in OPTIONAL_COLUMNS or str(row.get(c, "")).strip()]
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Append missing columns. A column with a human override (USER_COLUMNS) gets its empty `User_X` right after it."""
    for col in columns:
        if col not in df.columns:
            df[col] = ""
            human = human_column(col)
            if human in USER_COLUMNS and human not in df.columns:
                df.insert(df.columns.get_loc(col) + 1, human, "")


def set_values(df: pd.DataFrame, eid: str, values: dict[str, str]) -> None:
    ensure_columns(df, list(values))
    mask = df["EID"].str.strip() == eid
    for col, val in values.items():
        df.loc[mask, col] = "" if val is None else str(val)


def fingerprints(df: pd.DataFrame) -> dict[str, str]:
    return {str(r["EID"]).strip(): row_fingerprint(r) for _, r in df.iterrows()}


@dataclass
class FingerprintDiff:
    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)

    @property
    def to_process(self) -> list[str]:
        return self.added + self.changed


def diff_fingerprints(current: dict[str, str], previous: dict[str, str]) -> FingerprintDiff:
    d = FingerprintDiff()
    for eid, fp in current.items():
        if eid not in previous:
            d.added.append(eid)
        elif previous[eid] != fp:
            d.changed.append(eid)
        else:
            d.unchanged.append(eid)
    d.removed = [eid for eid in previous if eid not in current]
    return d


def flag_papers(path: Path, failures: dict[str, tuple[str, str]]) -> None:
    """Mark papers FAILED. `failures` maps EID -> (stage, error). Single writer: call from the stage node."""
    if not failures:
        return
    df = read_masterlist(path)
    eids = df["EID"].str.strip()
    for eid, (stage, error) in failures.items():
        mask = eids == eid
        df.loc[mask, "RC_Status"] = "FAILED"
        df.loc[mask, "RC_Failed_Stage"] = stage
        df.loc[mask, "RC_Error"] = " ".join(str(error).split())[:500]
    write_masterlist(df, path)


def clear_flags(path: Path, eids: list[str]) -> None:
    df = read_masterlist(path)
    mask = df["EID"].str.strip().isin(eids)
    df.loc[mask, CONTROL_COLUMNS] = ""
    write_masterlist(df, path)


USER_PREFIX = "User_"
USER_COLUMNS = ["User_Screening_Decision", "User_Screening_Reason", "User_Reproducibility_Status"]


def human_column(column: str) -> str:
    return f"{USER_PREFIX}{column}"


def effective_value(row: pd.Series, column: str) -> str:
    """The human-corrected value of `column` if one is filled in, else the pipeline's value."""
    human = str(row.get(human_column(column), "") or "").strip()
    return human if human else str(row.get(column, "") or "")


def human_influenced(df: pd.DataFrame) -> pd.Series:
    """Rows where any `User_*` column is filled in."""
    cols = [c for c in df.columns if c.startswith(USER_PREFIX)]
    if not cols:
        return pd.Series(False, index=df.index)
    return df[cols].apply(lambda r: any(str(v).strip() for v in r), axis=1)
