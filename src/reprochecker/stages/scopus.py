"""Scopus Search API -> `scopus_search.csv`.

Uses the COMPLETE view (abstracts, full author list, keywords), which needs
the request to come from an entitled network or an
institutional token. Pagination uses cursors, so result sets beyond 5,000
records work. Every raw page is appended to `scopus_raw.jsonl`; a rerun with
the same query and an existing raw file re-parses it without spending quota
(pass `refresh=True` to query again).

Scopus results drift: records are added (and re-indexed) long after
publication. Every page in the raw file therefore carries its `retrieved_at`
UTC timestamp, and the stage records when the search ran, how many records
Scopus reported, and how many were retrieved (`search_metadata.json`).
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import pandas as pd

from ..config import ScopusConfig
from ..masterlist import COLUMNS, write_masterlist
from ..tracing import Tracer

SEARCH_URL = "https://api.elsevier.com/content/search/scopus"


class ScopusError(RuntimeError):
    pass


class ScopusClient:
    def __init__(self, cfg: ScopusConfig, tracer: Tracer | None = None, transport: httpx.BaseTransport | None = None):
        api_key = os.environ.get(cfg.api_key_env, "").strip()
        if not api_key:
            raise ScopusError(f"Environment variable {cfg.api_key_env} is not set (see .env.example).")
        headers = {"X-ELS-APIKey": api_key, "Accept": "application/json"}
        token = os.environ.get(cfg.insttoken_env, "").strip()
        if token:
            headers["X-ELS-Insttoken"] = token
        self.cfg = cfg
        self.tracer = tracer
        self.http = httpx.Client(headers=headers, timeout=cfg.timeout_s, transport=transport)

    def _get(self, params: dict[str, Any], attempts: int = 4) -> httpx.Response:
        for i in range(attempts):
            r = self.http.get(SEARCH_URL, params=params)
            if self.tracer:
                self.tracer.event(
                    "http",
                    service="scopus_search",
                    status=r.status_code,
                    cursor=params.get("cursor"),
                    total=None if r.status_code != 200 else r.json().get("search-results", {}).get("opensearch:totalResults"),
                    quota_remaining=r.headers.get("X-RateLimit-Remaining"),
                )
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2**i)
                continue
            if r.status_code in (401, 403):
                msg = _error_message(r)
                hint = ""
                if self.cfg.view == "COMPLETE":
                    hint = (
                        " The COMPLETE view needs an entitled (institutional) network or an "
                        "institutional token; check the connection, or set scopus.view: STANDARD "
                        "(no abstracts) in run.yaml."
                    )
                raise ScopusError(f"Scopus refused the request ({r.status_code}): {msg}.{hint}")
            if r.status_code >= 400:
                raise ScopusError(f"Scopus error {r.status_code}: {_error_message(r)}")
            return r
        raise ScopusError(f"Scopus still failing after {attempts} attempts (last status {r.status_code}).")

    def pages(self, query: str) -> Iterator[dict[str, Any]]:
        """Yield raw `search-results` pages until exhausted or `max_results` reached."""
        cursor, fetched = "*", 0
        while True:
            count = self.cfg.page_size
            if self.cfg.max_results:
                count = min(count, self.cfg.max_results - fetched)
            params = {"query": query, "view": self.cfg.view, "count": count, "cursor": cursor}
            page = self._get(params).json()["search-results"]
            entries = [e for e in page.get("entry", []) if "error" not in e]
            yield page
            fetched += len(entries)
            total = int(page.get("opensearch:totalResults", 0))
            next_cursor = (page.get("cursor") or {}).get("@next")
            if not entries or fetched >= total or not next_cursor or next_cursor == cursor:
                return
            if self.cfg.max_results and fetched >= self.cfg.max_results:
                return
            cursor = next_cursor


def _error_message(r: httpx.Response) -> str:
    try:
        body = r.json()
        err = body.get("service-error", {}).get("status", {})
        return err.get("statusText") or body.get("error-response", {}).get("error-message") or r.text[:300]
    except Exception:
        return r.text[:300]


def _join(values: list[str]) -> str:
    return "; ".join(v for v in values if v)


def entry_to_row(e: dict[str, Any]) -> dict[str, str]:
    """Map a Scopus Search API entry to Scopus-export column names."""
    authors = e.get("author") or []
    page_range = e.get("prism:pageRange") or ""
    page_start, _, page_end = page_range.partition("-")
    link = next((l.get("@href") for l in e.get("link", []) if l.get("@ref") == "scopus"), "")
    keywords = e.get("authkeywords") or ""
    return {
        "EID": e.get("eid", ""),
        "Authors": _join([a.get("authname", "") for a in authors]) or e.get("dc:creator", ""),
        "Author full names": _join(
            [f"{a.get('surname', '')}, {a.get('given-name', '')} ({a.get('authid', '')})".strip() for a in authors]
        ),
        "Author(s) ID": _join([a.get("authid", "") for a in authors]),
        "Title": e.get("dc:title", ""),
        "Year": (e.get("prism:coverDate") or "")[:4],
        "Source title": e.get("prism:publicationName", ""),
        "Volume": e.get("prism:volume", ""),
        "Issue": e.get("prism:issueIdentifier", ""),
        "Art. No.": e.get("article-number", ""),
        "Page start": page_start,
        "Page end": page_end,
        "Cited by": e.get("citedby-count", ""),
        "DOI": e.get("prism:doi", ""),
        "Link": link,
        "Abstract": e.get("dc:description", ""),
        "Author Keywords": "; ".join(k.strip() for k in keywords.split("|") if k.strip()),
        "Document Type": e.get("subtypeDescription", ""),
        "Open Access": "All Open Access" if e.get("openaccessFlag") in (True, "true") else "",
        "Source": "Scopus",
        "RC_Status": "",
        "RC_Failed_Stage": "",
        "RC_Error": "",
    }


def _top_level(query: str) -> str:
    """The query with everything inside parentheses or quotes blanked out (same length)."""
    out, depth, quote = [], 0, None
    for ch in query:
        if quote:
            out.append(" ")
            if ch == quote:
                quote = None
        elif ch in "\"{":
            quote = "\"" if ch == "\"" else "}"
            out.append(" ")
        elif ch == "(":
            depth += 1
            out.append(" ")
        elif ch == ")":
            depth = max(0, depth - 1)
            out.append(" ")
        else:
            out.append(ch if depth == 0 else " ")
    return "".join(out)


def normalize_query(query: str) -> str:
    """Undo common copy-paste damage: JSON-escaped and typographic quotes, line breaks."""
    q = (query or "").replace('\\"', '"').replace("\\'", "'")
    q = q.translate(str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'"}))
    return " ".join(q.split())


def lint_query(query: str) -> list[str]:
    """Problems Scopus will not report but that change what the query means."""
    warnings = []
    if "\\" in query:
        warnings.append("The query contains a backslash, which Scopus does not accept.")
    top = _top_level(query)
    not_at = re.search(r"\bAND\s+NOT\b", top, re.I)
    if not_at:
        after = top[not_at.end():]
        if re.search(r"\b(AND|OR)\b", after, re.I):
            warnings.append(
                "Terms follow AND NOT. Scopus applies AND NOT last, so everything after it (including "
                "PUBYEAR, LANGUAGE, DOCTYPE limits) becomes part of what is excluded, and those limits are "
                "not applied to the results. Move the AND NOT clause to the very end of the query."
            )
    if query.count("(") != query.count(")"):
        warnings.append("Unbalanced parentheses.")
    if query.count('"') % 2:
        warnings.append("Unbalanced double quotes.")
    return warnings


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_raw(raw_path: Path) -> tuple[str | None, list[dict[str, Any]], dict[str, Any]]:
    """Return (query, entries, info) from a raw jsonl file; info has retrieval times and the reported total."""
    query, entries, times, total = None, [], [], None
    with raw_path.open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            query = rec.get("query", query)
            if rec.get("retrieved_at"):
                times.append(rec["retrieved_at"])
            total = rec["page"].get("opensearch:totalResults", total)
            entries.extend(e for e in rec["page"].get("entry", []) if "error" not in e)
    info = {
        "retrieved_at": min(times) if times else None,
        "retrieval_finished_at": max(times) if times else None,
        "scopus_total_results": int(total) if total not in (None, "") else None,
    }
    return query, entries, info


def search_to_csv(
    query: str,
    raw_path: Path,
    csv_path: Path,
    cfg: ScopusConfig,
    tracer: Tracer | None = None,
    refresh: bool = False,
    transport: httpx.BaseTransport | None = None,
    on_page: Callable[[int, int | None], None] | None = None,
) -> dict[str, Any]:
    """Run the search (or reuse the raw file) and write the masterlist. Returns summary stats.

    `on_page(fetched, total)` is called after every page; it may raise to stop
    (e.g. on cancel). The raw file is only replaced when the search completes.
    """
    reused = False
    if raw_path.exists() and not refresh:
        raw_query, entries, info = read_raw(raw_path)
        reused = raw_query == query
    if not reused:
        client = ScopusClient(cfg, tracer, transport=transport)
        tmp = raw_path.with_suffix(".jsonl.tmp")
        entries = []
        try:
            with tmp.open("w", encoding="utf-8") as f:
                for page in client.pages(query):
                    rec = {"query": query, "retrieved_at": _utcnow(), "view": cfg.view, "page": page}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    entries.extend(e for e in page.get("entry", []) if "error" not in e)
                    if on_page:
                        total = page.get("opensearch:totalResults")
                        on_page(len(entries), int(total) if total else None)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(raw_path)
        _, _, info = read_raw(raw_path)

    rows = [entry_to_row(e) for e in entries]
    df = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates(subset="EID", keep="first")
    write_masterlist(df, csv_path)
    missing_abstracts = int((df["Abstract"].str.strip() == "").sum()) if len(df) else 0
    return {"records": len(df), "missing_abstracts": missing_abstracts, "reused_raw": reused, **info}
