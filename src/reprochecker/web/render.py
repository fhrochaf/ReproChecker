"""Readable views of run files: names people recognise, JSON as tables instead of raw text."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from markupsafe import Markup, escape

FILE_LABELS = {
    "scopus_search.csv": "Masterlist",
    "search_metadata.json": "Search record",
    "scopus_raw.jsonl": "Scopus responses",
    "dataset_access_reference.json": "Dataset access reference",
    "analysis_passes.jsonl": "Analyzer passes",
    "summary.json": "Summary",
    "run.yaml": "Configuration",
    "agents.yaml": "Agent definitions",
    "definitions.yaml": "Study definitions",
    "domain_reference.md": "Domain reference",
    "request.md": "Request",
    "manifest.json": "Run record",
}
ISO_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}:\d{2})(?:\.\d+)?(\+00:00|Z)?$")
URL_RE = re.compile(r"^https?://\S+$")
BACKUP_RE = re.compile(r"^(?P<stem>.+)\.(?P<ts>\d{8}-\d{6})\.bak(?P<suffix>\.\w+)$")


def file_label(path: str) -> str:
    """'01_search/scopus_raw.20261121-152048.bak.jsonl' -> 'Scopus responses (earlier copy, 2026-11-21 15:20)'."""
    name = Path(path).name
    m = BACKUP_RE.match(name)
    if m:
        ts = m["ts"]
        when = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}"
        return f"{file_label(m['stem'] + m['suffix'])} (earlier copy, {when})"
    if name in FILE_LABELS:
        return FILE_LABELS[name]
    return Path(name).stem.replace("_", " ").replace("-", " ").capitalize()


# Kept in the files for provenance, but of no use to someone reading them.
HIDDEN_KEYS = {"api"}
KEY_LABELS = {"doi": "DOI", "eid": "EID", "url": "URL", "source_url": "Source URL", "raw_file": "Responses"}


def _key(k: str) -> str:
    return KEY_LABELS.get(str(k), str(k).replace("_", " ").capitalize())


def _scalar(v: Any) -> Markup:
    if v is None or v == "":
        return Markup('<span class="muted">—</span>')
    if isinstance(v, bool):
        return Markup("yes" if v else "no")
    if isinstance(v, (int, float)):
        return Markup(f"{v:,}" if isinstance(v, int) else f"{v:,.3g}")
    s = str(v)
    m = ISO_RE.match(s)
    if m:
        return escape(f"{m[1]} {m[2]}" + (" UTC" if m[3] else ""))
    if URL_RE.match(s):
        return Markup(f'<a href="{escape(s)}" target="_blank" rel="noopener">{escape(s)}</a>')
    return escape(s)


def _homogeneous(items: list) -> list[str] | None:
    """Column names if `items` is a list of dicts that fits a table."""
    if not items or not all(isinstance(i, dict) for i in items):
        return None
    cols: list[str] = []
    for i in items:
        for k in i:
            if k not in cols and k not in HIDDEN_KEYS:
                cols.append(k)
    return cols if len(cols) <= 12 else None


def render(value: Any, depth: int = 0, limit: int = 300) -> Markup:
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if k not in HIDDEN_KEYS}
        rows = list(value.values())
        cols = _homogeneous(rows) if len(value) > 3 else None
        if cols and all("name" in r for r in rows):       # e.g. a reference keyed by normalised name
            return render(rows, depth, limit)
        if not value:
            return Markup('<span class="muted">—</span>')
        body = "".join(
            f"<tr><th>{escape(_key(k))}</th><td>"
            f"{escape(file_label(v)) if str(k).endswith('_file') and isinstance(v, str) and v else render(v, depth + 1, limit)}"
            f"</td></tr>" for k, v in value.items())
        return Markup(f'<table class="kv nested">{body}</table>')
    if isinstance(value, list):
        if not value:
            return Markup('<span class="muted">none</span>')
        shown, more = value[:limit], len(value) - limit
        cols = _homogeneous(shown)
        if cols and depth > 0 and len(cols) > 5:
            # Wide records inside another table: one label/value block per record reads better.
            blocks = "".join(f'<div class="record">{render(dict(r), depth + 1, limit)}</div>' for r in shown)
            return Markup(blocks)
        if cols:
            head = "".join(f"<th>{escape(_key(c))}</th>" for c in cols)
            body = "".join("<tr>" + "".join(f"<td>{render(r.get(c), depth + 1, limit)}</td>" for c in cols) + "</tr>"
                           for r in shown)
            extra = f'<p class="muted small">{more:,} more not shown.</p>' if more > 0 else ""
            return Markup(f'<div class="table-wrap"><table class="records"><thead><tr>{head}</tr></thead>'
                          f"<tbody>{body}</tbody></table></div>{extra}")
        if all(not isinstance(v, (dict, list)) for v in shown):
            return Markup(", ".join(str(_scalar(v)) for v in shown) + (f" … ({more:,} more)" if more > 0 else ""))
        return Markup("<ul class=\"plain\">" + "".join(f"<li>{render(v, depth + 1, limit)}</li>" for v in shown) + "</ul>")
    return _scalar(value)


def scopus_pages(path: Path) -> list[dict]:
    """One row per page of a raw Scopus retrieval."""
    rows = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            rec = json.loads(line)
            page = rec.get("page", {})
            entries = [e for e in page.get("entry", []) if "error" not in e]
            rows.append({"page": i, "retrieved_at": rec.get("retrieved_at"), "view": rec.get("view"),
                         "records_in_page": len(entries), "reported_total": int(page.get("opensearch:totalResults") or 0),
                         "first_record": (entries[0].get("dc:title") if entries else None)})
    return rows


def render_file(path: Path) -> tuple[str, Markup | str | None, dict | None]:
    """(kind, content, table): kind is 'table', 'html' or 'text'."""
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "html", render(json.loads(path.read_text(encoding="utf-8"))), None
    if suffix == ".jsonl":
        if path.name.startswith("scopus_raw"):
            return "html", render(scopus_pages(path)), None
        items = [json.loads(l) for _, l in zip(range(300), path.open(encoding="utf-8"))]
        return "html", render(items), None
    text = path.read_text(encoding="utf-8", errors="replace")
    if len(text) > 200_000:
        text = text[:200_000] + "\n… (shortened)"
    return "text", text, None
