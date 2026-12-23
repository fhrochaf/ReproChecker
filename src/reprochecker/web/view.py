"""Turn a run's manifest and search record into what the pages draw.

Stage stats used by the funnel (written by each stage into its manifest entry
via `stage_finished(..., **stats)`); missing keys are shown as pending:
    scopus_search      scopus_total_results, records, max_results
    screen_abstracts   screened, included, excluded
    acquire_fulltext   retrieved, not_retrieved
    assess_papers      assessed, by_status {label: count}
"""

from __future__ import annotations

from typing import Any

from ..config import STAGES

LABELS = {
    "build_query": "Query",
    "scopus_search": "Scopus search",
    "screen_abstracts": "Abstract screening",
    "acquire_fulltext": "Publication retrieval",
    "analyze_papers": "Paper analysis",
    "check_links": "Links",
    "research_datasets": "Dataset access",
    "assess_description": "Description",
    "assess_papers": "Assessment",
    "export": "Export",
}
# Stages whose agent reads reviewer feedback on a rerun (the {feedback} placeholder), with the field label.
# Other stages are rerun as they are.
FEEDBACK_STAGES = {
    "build_query": "Feedback for the query builder",
    "screen_abstracts": "Guidance for re-screening the abstracts",
    "analyze_papers": "Guidance for re-analysing the papers",
}

STATE_LABELS = {
    "pending": "pending", "running": "running", "review": "review", "done": "done",
    "failed": "failed", "paused": "paused", "cancelled": "cancelled", "interrupted": "interrupted",
}
# Stages that keep their results when stopped halfway. The others are quick, or (the Scopus
# search) start over, so no pause is offered while they run.
PAUSABLE_STAGES = ("screen_abstracts", "acquire_fulltext", "analyze_papers", "check_links", "research_datasets",
                   "assess_description", "assess_papers")


def _stage_state(key: str, st: dict, active: bool, pending_gate: dict | None) -> str:
    if pending_gate and pending_gate.get("stage") == key:
        return "review"
    status = st.get("status", "pending")
    if status == "running":
        return "running" if active else "interrupted"
    return status if status in STATE_LABELS else "pending"


def _summary(key: str, st: dict) -> str:
    if st.get("status") != "done":
        return ""
    if key == "build_query":
        return {"provided": "query provided", "query_builder": "query generated"}.get(st.get("source"), "query ready")
    if key == "scopus_search":
        parts = [f"{st.get('records', 0):,} records"]
        if st.get("missing_abstracts"):
            parts.append(f"{st['missing_abstracts']} without abstract")
        return ", ".join(parts)
    if key == "screen_abstracts":
        return f"{st.get('included', 0):,} included, {st.get('excluded', 0):,} excluded" + _failed(st)
    if key == "acquire_fulltext":
        return f"{st.get('retrieved', 0):,} of {st.get('sought', 0):,} publications found" + _failed(st)
    if key == "analyze_papers":
        return f"{st.get('analyzed', 0):,} papers analysed" + _failed(st)
    if key == "check_links":
        return f"{st.get('checked', 0):,} papers with their links checked" + _failed(st)
    if key == "research_datasets":
        return f"{st.get('reference_entries', 0):,} datasets in the reference" + _failed(st)
    if key == "assess_description":
        return f"{st.get('assessed', 0):,} papers' descriptions assessed" + _failed(st)
    if key == "assess_papers":
        return f"{st.get('assessed', 0):,} papers assessed" + _failed(st)
    if key == "export":
        return "summary.json written"
    return ""


def _failed(st: dict) -> str:
    return f", {st['failed']} failed" if st.get("failed") else ""


def pipeline(ov: dict, gates: dict[str, str]) -> list[dict[str, Any]]:
    stations = []
    for i, key in enumerate(STAGES):
        st = ov["stages"].get(key, {})
        state = _stage_state(key, st, ov["active"], ov["pending_gate"])
        progress = None
        if state in ("running", "interrupted", "paused", "cancelled") and st.get("progress"):
            p = dict(st["progress"])
            p["pct"] = round(100 * p["done"] / p["total"], 1) if p.get("total") else None
            progress = p
        passed = state == "done" and not (ov["pending_gate"] and ov["pending_gate"].get("stage") == key)
        if passed:
            fill = 100
        elif progress and progress.get("pct") is not None:
            fill = min(100, progress["pct"])
        else:
            fill = 0
        stations.append({
            "key": key,
            "index": i + 1,
            "label": LABELS.get(key, key.replace("_", " ")),
            "state": state,
            "state_label": STATE_LABELS.get(state, state),
            "gate": gates.get(key, "review"),
            "gate_class": "passed" if passed else ("review" if gates.get(key) == "review" else ""),
            "track_fill": fill,
            "progress": progress,
            "summary": _summary(key, st),
            "sub": (f"{progress['pct']:.0f}%" if progress and progress.get("pct") is not None else
                    "review" if state == "review" else ""),
            "outputs": list(st.get("outputs", {})) if state in ("done", "review") else [],
            "finished_at": st.get("finished_at") if state == "done" else None,
        })
    # A worker that has started but not yet marked its stage: show the next stage as starting.
    if ov["active"] and not any(p["state"] == "running" for p in stations):
        nxt = next((p for p in stations if p["state"] not in ("done",)), None)
        if nxt:
            nxt.update(state="running", state_label="starting", sub="starting")
    return stations


def _figures(st: dict) -> dict:
    """A stage's funnel figures: final ones once done; while it runs or is stopped halfway, those of the
    current pass so far (none until it reports them), never the previous pass's."""
    if st.get("status") in ("running", "paused", "cancelled"):
        return (st.get("progress") or {}).get("counts") or {}
    return st


def funnel(ov: dict, search: dict | None, class_labels: list[str]) -> list[dict[str, Any]]:
    stages = ov["stages"]
    last = (search or {}).get("retrievals") or []
    last = last[-1] if last else {}
    scr = _figures(stages.get("screen_abstracts", {}))
    ft = _figures(stages.get("acquire_fulltext", {}))
    asm = _figures(stages.get("assess_papers", {}))
    by_status = asm.get("by_status") or {}
    assessed = asm.get("assessed")
    classes = []
    for label in class_labels:
        n = by_status.get(label) if assessed is not None else None
        classes.append({"label": label.replace("_", " ").lower().capitalize(), "n": n,
                        "pct": round(100 * n / assessed, 1) if n and assessed else 0})
    retrieved = last.get("records_retrieved")
    reported = last.get("scopus_total_results")
    note = None
    search_st = stages.get("scopus_search", {})
    if search_st.get("status") == "running":
        prog = search_st.get("progress") or {}
        reported, retrieved = prog.get("total"), prog.get("done")
        note = f"{retrieved:,} retrieved so far" if retrieved is not None else None
    elif retrieved is not None and reported is not None and retrieved != reported:
        note = f"{retrieved:,} retrieved" + (f" (cap {last['max_results']:,})" if last.get("max_results") else "")
    return [
        {"phase": "Identification", "main": {"label": "records reported by Scopus", "n": reported, "note": note},
         "side": None},
        {"phase": "Screening", "main": {"label": "abstracts screened", "n": scr.get("screened")},
         "side": {"label": "excluded", "n": scr.get("excluded")}},
        {"phase": "Retrieval", "main": {"label": "publications retrieved", "n": ft.get("retrieved")},
         "side": {"label": "not retrieved", "n": ft.get("not_retrieved")}},
        {"phase": "Assessment", "main": {"label": "papers assessed", "n": assessed}, "side": None,
         "classes": classes},
    ]


def can_pause(ov: dict) -> bool:
    """A worker is running a stage that can be paused, and no stop has been asked for yet."""
    if not (ov["active"] and ov["busy"]) or ov["pause_requested"] or ov["cancel_requested"]:
        return False
    return any(ov["stages"].get(k, {}).get("status") == "running" for k in PAUSABLE_STAGES)


def all_done(ov: dict) -> bool:
    return all(ov["stages"].get(k, {}).get("status") == "done" for k in STAGES)


def run_state(ov: dict) -> tuple[str, str, str]:
    """(state key for change detection, chip class, chip label)."""
    status = ov["status"]
    if status == "completed" and not all_done(ov):
        # Finished before later stages existed (or were reset): continuing runs them.
        status = "stopped"
    if ov["active"]:
        return "running", "running", "running"
    if ov["pending_gate"]:
        stage = ov["pending_gate"]["stage"]
        return f"review:{stage}", "review", f"review · {LABELS.get(stage, stage)}"
    if status.startswith("waiting_review:"):  # gate pending but checkpoint not yet readable
        stage = status.split(":", 1)[1]
        return f"review:{stage}", "review", f"review · {LABELS.get(stage, stage)}"
    return status, status, status


def mini_stops(ov: dict) -> list[str]:
    return [_stage_state(k, ov["stages"].get(k, {}), ov["active"], ov["pending_gate"]) for k in STAGES]
