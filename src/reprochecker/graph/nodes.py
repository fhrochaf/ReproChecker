"""Stage nodes. Each reads its inputs from the run directory and writes its outputs there."""

from __future__ import annotations

from datetime import datetime, timezone

from ..runs import Run
from ..stages.scopus import SEARCH_URL, lint_query, normalize_query, search_to_csv
from .state import RunState


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _consume_feedback(state: RunState, stage: str) -> tuple[bool, str, dict[str, str]]:
    fb = dict(state.get("feedback") or {})
    rerun = stage in fb
    text = fb.pop(stage, "") or ""
    return rerun, text, fb


def build_query(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, feedback, remaining = _consume_feedback(state, "build_query")
    run.stage_started("build_query")

    search = run.read_search()
    extra: dict = {}
    if run.query and not rerun:
        # Query given at run creation (or already built): no LLM call.
        extra["source"] = search.get("query_source") or "existing"
    else:
        if not run.request:
            raise ValueError("No request to build a query from; edit the query instead (search_metadata.json).")
        agents = run.agents()
        result = agents["query_builder"].invoke({"request": run.request, "feedback": feedback})
        run.backup(run.search_path)
        search.update(
            query=normalize_query(result.query),
            query_source="query_builder",
            query_rationale=result.rationale.strip(),
            query_built_at=_utcnow(),
            query_feedback=feedback or None,
            query_model=agents["query_builder"].model_id,
        )
        extra.update(source="query_builder", agents_sha256=agents.sha256,
                     definitions_sha256=run.definitions().sha256, feedback=feedback or None)

    search["query_warnings"] = lint_query(search.get("query") or "")
    run.write_search(search)
    for w in search["query_warnings"]:
        run.tracer.event("warning", stage="build_query", message=w)
    extra["query_warnings"] = len(search["query_warnings"])
    run.stage_finished("build_query", [run.search_path], **extra)
    return {"feedback": remaining}


def scopus_search(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, _, remaining = _consume_feedback(state, "scopus_search")
    run.stage_started("scopus_search")

    query = normalize_query(run.query or "")
    if not query:
        raise ValueError(f"No query in {run.search_path} (field 'query')")
    if query != run.query:  # e.g. pasted with escaped quotes; record what is actually sent
        fixed = run.read_search()
        fixed.update(query=query, query_warnings=lint_query(query))
        run.write_search(fixed)
    search_dir = run.stage_dir("scopus_search")
    raw_path = search_dir / "scopus_raw.jsonl"
    run.backup(run.scopus_csv)  # never silently lose manual edits to the masterlist
    search = run.read_search()
    if rerun:
        # Keep the earlier retrieval: results drift as Scopus re-indexes.
        backup = run.backup(raw_path)
        if backup and search.get("retrievals"):
            search["retrievals"][-1]["raw_file"] = backup.name

    def on_page(fetched: int, total: int | None) -> None:
        run.stage_progress("scopus_search", fetched, total, unit="records")
        run.check_cancel()

    cfg = run.config.scopus
    stats = search_to_csv(query, raw_path, run.scopus_csv, cfg, tracer=run.tracer, refresh=rerun, on_page=on_page)
    if stats["missing_abstracts"]:
        run.tracer.event("warning", stage="scopus_search", message=f"{stats['missing_abstracts']} records without abstract")

    retrieval = {
        "query": query,
        "retrieved_at": stats["retrieved_at"],
        "retrieval_finished_at": stats["retrieval_finished_at"],
        "scopus_total_results": stats["scopus_total_results"],
        "records_retrieved": stats["records"],
        "records_without_abstract": stats["missing_abstracts"],
        "view": cfg.view,
        "max_results": cfg.max_results,
        "api": SEARCH_URL,
        "raw_file": raw_path.name,
    }
    search["query_warnings"] = lint_query(query)
    retrievals = search.setdefault("retrievals", [])
    if not stats["reused_raw"] or not retrievals:
        retrievals.append(retrieval)  # a reused raw file is not a new retrieval
    run.write_search(search)

    run.stage_finished("scopus_search", [run.scopus_csv, raw_path, run.search_path], query=query, **stats)
    return {"feedback": remaining}


def finish(state: RunState) -> dict:
    run = Run(state["run_dir"])
    def fn(m):
        m["status"] = "completed"
        m.pop("note", None)
    run.update_manifest(fn)
    return {}
