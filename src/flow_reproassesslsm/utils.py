import json
import re
from pathlib import Path
from typing import TypeVar

import pandas as pd
from crewai.core.providers.human_input import (
    SyncHumanInputProvider,
    _async_readline,
    set_provider,
)
from rapidfuzz import fuzz

from flow_reproassesslsm.models import (
    AvailabilityOutput,
    DatasetAvailabilityEntry,
    DatasetEntry,
    MethodEntry,
)

EntryT = TypeVar("EntryT", bound=DatasetEntry | MethodEntry)


class LSMFeedbackProvider(SyncHumanInputProvider):
    """Human-input provider that labels the review panel with the publication EID.

    crewAI resolves the active provider via a ContextVar (see
    crewai.core.providers.human_input.get_provider), so a single instance
    is registered once at import time and `current_eid` is updated by the
    Flow before each crew run.
    """

    def __init__(self):
        self.current_eid: str = ""

    def _build_panel(self):
        from rich.panel import Panel
        from rich.text import Text

        content = Text()
        content.append(
            f"Publication EID: {self.current_eid}\n\n"
            "Provide feedback on the Final Result above.\n\n"
            "• If you are happy with the result, simply hit Enter without typing anything.\n"
            "• Otherwise, provide specific improvement requests.\n"
            "• You can provide multiple rounds of feedback until satisfied.",
            style="yellow",
        )
        return Panel(content, title="💬 Human Feedback Required", border_style="yellow", padding=(1, 2))

    def _prompt_input(self, crew):
        from crewai.events.event_listener import event_listener

        formatter = event_listener.formatter
        formatter.pause_live_updates()
        try:
            formatter.console.print(self._build_panel())
            response = input()
            if response.strip() != "":
                formatter.console.print("\n[cyan]Processing your feedback...[/cyan]")
            return response
        finally:
            formatter.resume_live_updates()

    async def _prompt_input_async(self, crew):
        from crewai.events.event_listener import event_listener

        formatter = event_listener.formatter
        formatter.pause_live_updates()
        try:
            formatter.console.print(self._build_panel())
            response = await _async_readline()
            if response.strip() != "":
                formatter.console.print("\n[cyan]Processing your feedback...[/cyan]")
            return response
        finally:
            formatter.resume_live_updates()


feedback_provider = LSMFeedbackProvider()
set_provider(feedback_provider)

# rapidfuzz token_set_ratio threshold for treating two entries' names as the
# same real-world dataset/method across independent runs, after _normalize_name.
NAME_CLUSTER_THRESHOLD = 75.0


def _normalize_name(name: str) -> str:
    """Strip citation suffixes and normalize punctuation so runs that render
    the same method/dataset name differently still cluster together, e.g.
    "Faster-RCNN" vs "Faster R-CNN (Ren et al. 2016)" (token_set_ratio ~49
    unnormalized, ~87 normalized).
    """
    name = re.sub(r"\([^)]*\)", "", name)  # drop parenthetical citations
    name = re.sub(r"[-_/]", " ", name)  # hyphens/underscores/slashes -> space
    return re.sub(r"\s+", " ", name).strip().lower()

# Webpage_* columns filled in by run_repro_check / already present in the
# inputs CSV. If the required ones are present for a row, artifact
# availability checking is skipped and those values are reused instead.
REQUIRED_AVAILABILITY_FIELDS = [
    "Webpage_Access_Status",
    "Webpage_Data_Status",
    "Webpage_Code_Status",
]

# Some rows were prefilled from an older/manual process whose JSON shape and
# status vocabulary differ from what the current pipeline writes: entries may
# come wrapped as {"datasets": [...]} / {"methods": [...]} instead of a bare
# array, and use a richer status vocabulary instead of MENTIONED/NOT_MENTIONED.
_DATASET_STATUS_ALIASES = {
    "AVAILABLE": "MENTIONED",
    "PARTIALLY_AVAILABLE": "MENTIONED",
    "NOT_AVAILABLE": "NOT_MENTIONED",
}
_METHOD_CODE_STATUS_ALIASES = {
    "FOUND": "MENTIONED",
    "NOT_FOUND": "NOT_MENTIONED",
    "N/A": "NOT_MENTIONED",
}


def _ensure_str_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Force the given columns to object dtype (creating them if absent).

    Columns that are all-blank in the CSV get inferred as float64 (NaN) on
    read; assigning a string into them via .loc then raises LossySetitemError
    instead of silently upcasting, so we normalize the dtype up front.
    """
    for col in columns:
        if col not in df.columns:
            df[col] = pd.Series([pd.NA] * len(df), index=df.index, dtype="object")
        elif df[col].dtype != object:
            df[col] = df[col].astype(object)


def _get_row(df: pd.DataFrame, publication_id: str) -> pd.Series | None:
    mask = df["EID"].astype(str).str.strip() == str(publication_id).strip()
    if not mask.any():
        return None
    return df.loc[mask].iloc[0]


def _row_has_prefilled_availability(df: pd.DataFrame, row: pd.Series) -> bool:
    if not all(field in df.columns for field in REQUIRED_AVAILABILITY_FIELDS):
        return False

    if row.get(REQUIRED_AVAILABILITY_FIELDS[0]).strip() != "ACCESSIBLE":
        return False
    else:
        return any(pd.notna(row.get(field)) and str(row.get(field)).strip() for field in REQUIRED_AVAILABILITY_FIELDS[1:])


def _parse_json_list(value, wrapper_key: str) -> list[dict]:
    if value is None or pd.isna(value) or not str(value).strip():
        return []
    parsed = json.loads(value)
    if isinstance(parsed, dict):
        parsed = parsed.get(wrapper_key, [])
    return parsed


def _coerce_dataset_entry(d: dict) -> DatasetEntry:
    status = d.get("status")
    return DatasetEntry(**{**d, "status": _DATASET_STATUS_ALIASES.get(status, status)})


def _coerce_method_entry(c: dict) -> MethodEntry:
    """Coerce a method dict into MethodEntry, translating both the current
    shape (name/method_type/source/link/status/verbatim) and the legacy
    shape (name/method_type/summary/code_status/code_link/reused_citation)
    written by older/manual prefills.
    """
    status = c.get("status", c.get("code_status"))
    return MethodEntry(
        name=c.get("name"),
        method_type=c.get("method_type"),
        summary=c.get("summary"),
        source=c.get("source", c.get("reused_citation")),
        link=c.get("link", c.get("code_link")),
        status=_METHOD_CODE_STATUS_ALIASES.get(status, status),
        verbatim=c.get("verbatim"),
    )


def merge_entries(runs: list[list[EntryT]], min_votes: int | None = None) -> list[EntryT]:
    """Consolidate entries from N independent extraction runs of the same
    check task into one list, via fuzzy-name clustering + majority vote.

    An entry survives only if a fuzzy-matching name shows up in at least
    `min_votes` of the `len(runs)` runs. Within a surviving cluster, the
    entry with a non-null link is preferred as the representative (falling
    back to whichever has the most non-null fields), so a run that actually
    found the link wins over runs that only found the bare mention.
    """
    if min_votes is None:
        min_votes = min(2, len(runs))
    clusters: list[list[EntryT]] = []
    for run in runs:
        for entry in run:
            cluster = next(
                (
                    c
                    for c in clusters
                    if fuzz.token_set_ratio(_normalize_name(entry.name), _normalize_name(c[0].name))
                    >= NAME_CLUSTER_THRESHOLD
                ),
                None,
            )
            if cluster is not None:
                cluster.append(entry)
            else:
                clusters.append([entry])

    def representative(cluster: list[EntryT]) -> EntryT:
        with_link = [e for e in cluster if e.link]
        pool = with_link or cluster
        return max(
            pool,
            key=lambda e: sum(bool(getattr(e, f, None)) for f in ("source", "link", "verbatim", "summary")),
        )

    return [representative(c) for c in clusters if len(c) >= min_votes]


def covered_dataset_names(reference: dict) -> list[str]:
    """Every dataset name already catalogued in the reference (its keys)."""
    return list(reference.keys())


def missing_dataset_names(datasets: list[DatasetEntry], reference: dict) -> list[str]:
    """Names from `datasets` that don't fuzzy-match any name already in the
    reference, deduplicated and in first-seen order.

    Reuses the same name-normalization/threshold as merge_entries so
    "Sentinel-2" and "Sentinel-2 imagery" cluster as the same dataset here
    too. Matching is against dataset names only, never against the
    summary/availability text.
    """
    covered = [_normalize_name(name) for name in covered_dataset_names(reference)]
    missing: list[str] = []
    seen: list[str] = []
    for entry in datasets:
        normalized = _normalize_name(entry.name)
        if any(fuzz.token_set_ratio(normalized, c) >= NAME_CLUSTER_THRESHOLD for c in covered):
            continue
        if any(fuzz.token_set_ratio(normalized, s) >= NAME_CLUSTER_THRESHOLD for s in seen):
            continue
        missing.append(entry.name)
        seen.append(normalized)
    return missing


def append_dataset_reference_entries(reference_path: Path, entries: list[DatasetAvailabilityEntry]) -> None:
    """Append newly-researched entries to the JSON reference file, keyed by
    name, matching the shape of its existing hand-curated entries."""
    if not entries:
        return
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    for entry in entries:
        reference[entry.name] = {
            "summary": entry.summary,
            "availability": f"{entry.availability} — {entry.availability_notes}",
            "verified_via": entry.source_url or "",
        }
    reference_path.write_text(json.dumps(reference, indent=2, ensure_ascii=False), encoding="utf-8")


def dataset_reference_context(datasets: list[DatasetEntry], reference: dict) -> str:
    """Build the slim availability-only context report_elaborator sees: for
    each paper dataset, every reference entry whose name contains it as a
    substring or fuzzy-matches it by name, reduced to just its name and
    "availability" field (dropping summary/verified_via).

    Matching is against dataset names only, never against the whole
    summary/availability text.
    """
    matches: dict[str, str] = {}
    for entry in datasets:
        name = entry.name
        normalized = _normalize_name(name)
        for ref_name, ref_data in reference.items():
            if ref_name in matches:
                continue
            name_contained = name.lower() in ref_name.lower()
            fuzzy_match = fuzz.token_set_ratio(normalized, _normalize_name(ref_name)) >= NAME_CLUSTER_THRESHOLD
            if name_contained or fuzzy_match:
                matches[ref_name] = ref_data.get("availability", "")
    return json.dumps(matches, indent=2, ensure_ascii=False)


def _availability_from_row(row: pd.Series) -> AvailabilityOutput:
    author_statement = row.get("Webpage_Author_Statement")
    return AvailabilityOutput(
        access_status=str(row["Webpage_Access_Status"]).strip(),
        data_status=str(row["Webpage_Data_Status"]).strip(),
        data_links=[_coerce_dataset_entry(d) for d in _parse_json_list(row.get("Webpage_Data_Links"), "datasets")],
        code_status=str(row["Webpage_Code_Status"]).strip(),
        code_links=[_coerce_method_entry(c) for c in _parse_json_list(row.get("Webpage_Code_Links"), "methods")],
        author_statement=str(author_statement).strip() if pd.notna(author_statement) and str(author_statement).strip() else None,
    )
