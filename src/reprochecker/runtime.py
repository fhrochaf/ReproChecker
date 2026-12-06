"""Service layer shared by the CLI and the web UI.

Neither front-end touches the graph directly; they call these functions:

    run = create_run("request...", name=..., query=None, config=RunConfig(...))
    status = advance(run)                    # start, or resume after a pause, cancel or crash
    status = decide(run, "approve")          # answer the pending gate
    status = decide(run, "rerun", "narrow to optical imagery")
    status = get_status(run)
    pause(run)                               # from another process: stop, keeping the work done

Each call opens the run's SQLite checkpoint, invokes the graph until it
finishes or reaches a gate, and closes it again, so a run can be continued
later from either front-end. `advance` and `decide` hold the run's lock
(`RunBusy` if another process has it). `overview` reads only the manifest
and is safe to poll while a worker is running.
"""

from __future__ import annotations

import shutil
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from .config import STAGES, RunConfig
from .graph import build_graph
from .runs import Run, RunCancelled, RunPaused

load_dotenv()


@dataclass
class RunStatus:
    name: str
    status: str
    pending_gate: dict[str, Any] | None = None
    next_nodes: list[str] = field(default_factory=list)
    stages: dict[str, str] = field(default_factory=dict)
    query_warnings: list[str] = field(default_factory=list)


def create_run(request: str | None = None, *, name: str | None = None, query: str | None = None,
               config: RunConfig | None = None, runs_dir=None, agents_file=None,
               definitions_file=None, domain_reference=None) -> Run:
    """Create a run directory; the study files default to the packaged templates. Validates them before returning."""
    run = Run.create(request, name=name, runs_dir=runs_dir, config=config, query=query,
                     agents_file=agents_file, definitions_file=definitions_file,
                     domain_reference=domain_reference)
    try:
        run.agents()  # fail now, not at the first LLM stage, if the study files don't validate
    except Exception:
        shutil.rmtree(run.root, ignore_errors=True)
        raise
    run.tracer.event("run_created", name=run.manifest["name"], run_id=run.run_id)
    return run


def _thread(run: Run) -> dict[str, Any]:
    return {"configurable": {"thread_id": run.thread_id}, "callbacks": [run.tracer.callback()]}


def _pending_gate(snapshot) -> dict[str, Any] | None:
    interrupts = getattr(snapshot, "interrupts", None)
    if interrupts is None:
        interrupts = [i for t in snapshot.tasks for i in t.interrupts]
    return interrupts[0].value if interrupts else None


def _status(run: Run, graph) -> RunStatus:
    snap = graph.get_state(_thread(run))
    m = run.manifest
    return RunStatus(
        name=m["name"],
        status=m["status"],
        pending_gate=_pending_gate(snap),
        next_nodes=list(snap.next),
        stages={s: v["status"] for s, v in m["stages"].items()},
        query_warnings=_query_warnings(run),
    )


def _query_warnings(run: Run) -> list[str]:
    try:
        return list(run.read_search().get("query_warnings") or [])
    except (FileNotFoundError, ValueError):
        return []


def _invoke(run: Run, payload) -> RunStatus:
    with SqliteSaver.from_conn_string(str(run.checkpoint_path)) as saver:
        graph = build_graph(checkpointer=saver)
        try:
            graph.invoke(payload, _thread(run))
        except RunCancelled:
            _record_stop(run, "cancelled")
        except RunPaused:
            _record_stop(run, "paused")
        except Exception as e:
            _record_failure(run, e)
            raise
        finally:
            _clear_requests(run)
        return _status(run, graph)


def _clear_requests(run: Run) -> None:
    run.clear_cancel()
    run.clear_pause()


def _record_stop(run: Run, status: str) -> None:
    def fn(m):
        m["status"] = status
        for s in m["stages"].values():
            if s["status"] == "running":
                s["status"] = status
    run.update_manifest(fn)
    run.tracer.event(f"run_{status}")


def _record_failure(run: Run, e: Exception) -> None:
    def fn(m):
        m["status"] = "failed"
        for s in m["stages"].values():
            if s["status"] == "running":
                s.update(status="failed", error=repr(e))
    run.update_manifest(fn)
    run.tracer.event("run_failed", error=repr(e), traceback=traceback.format_exc())


def advance(run: Run) -> RunStatus:
    """Start the run, or continue it from its last checkpoint (after a pause, a cancel or a crash)."""
    with run.lock():
        _clear_requests(run)
        with SqliteSaver.from_conn_string(str(run.checkpoint_path)) as saver:
            graph = build_graph(checkpointer=saver)
            snap = graph.get_state(_thread(run))
            if _pending_gate(snap):
                return _status(run, graph)  # waiting for decide()
            started = bool(snap.values)
            finished = started and not snap.next
        payload = None if started else {"run_dir": str(run.root), "feedback": {}}
        if finished:
            pending = _first_pending_stage(run)
            if pending is None or run.manifest["status"] == "aborted":
                with SqliteSaver.from_conn_string(str(run.checkpoint_path)) as saver:
                    return _status(run, build_graph(checkpointer=saver))
            # The graph ended before all stages existed: continue on a new thread at the first pending stage.
            new_thread = f"{run.run_id}-{pending}"
            run.update_manifest(lambda m: m.update(thread_id=new_thread))
            payload = {"run_dir": str(run.root), "feedback": {}, "start_at": pending}
            run.tracer.event("run_continued", start_at=pending)
        else:
            run.tracer.event("run_resumed" if started else "run_started")
        return _invoke(run, payload)


def _first_pending_stage(run: Run) -> str | None:
    stages = run.manifest["stages"]
    for s in STAGES:
        if stages.get(s, {}).get("status") != "done":
            return s
    return None


def decide(run: Run, action: str, feedback: str | None = None) -> RunStatus:
    """Answer the pending gate and continue until the next gate or the end."""
    with run.lock():
        _clear_requests(run)
        status = get_status(run)
        if not status.pending_gate:
            raise RuntimeError(f"Run '{status.name}' is not waiting at a gate (status: {status.status}).")
        return _invoke(run, Command(resume={"action": action, "feedback": feedback}))


def restart(run: Run, stage: str, redo_all: bool = False) -> RunStatus:
    """Run again from `stage`: it and every later stage are reset and run anew.

    Per-paper stages still skip papers whose inputs have not changed, unless
    `redo_all` is set (it applies to `stage` itself).
    """
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    with run.lock():
        _clear_requests(run)
        later = STAGES[STAGES.index(stage):]

        def fn(m):
            for s in later:
                m["stages"][s] = {"status": "pending"}
            m["status"] = "running"
            m["thread_id"] = f"{m['run_id']}-{stage}-{uuid.uuid4().hex[:6]}"
        run.update_manifest(fn)
        run.tracer.event("run_restarted", stage=stage, redo_all=redo_all)
        feedback = {stage: run.stacked_feedback(stage)} if redo_all else {}
        payload = {"run_dir": str(run.root), "feedback": feedback, "start_at": stage}
        return _invoke(run, payload)


def pause(run: Run) -> None:
    """Ask the running stage to finish the work in progress, save it and stop. `advance` resumes."""
    run.request_pause()
    run.tracer.event("pause_requested")


def cancel(run: Run) -> None:
    """Ask the running stage to stop at its next safe point, dropping the work in progress.
    `advance` continues from the last saved results."""
    run.request_cancel()
    run.tracer.event("cancel_requested")


def overview(run: Run) -> dict[str, Any]:
    """Run state from the manifest only (no checkpoint access): safe to poll from the UI."""
    m = run.manifest
    status = m["status"]
    pending = None
    if status.startswith("waiting_review:"):
        stage = status.split(":", 1)[1]
        pending = {"stage": stage, "outputs": list(m["stages"][stage].get("outputs", {}))}
    busy = run.is_busy()
    return {
        "name": m["name"],
        "status": status,
        "busy": busy,
        "pending_gate": None if busy else pending,
        "stages": m["stages"],
        "gates": m["gates"],
        "created_at": m["created_at"],
        "cancel_requested": run.cancel_requested,
        "pause_requested": run.pause_requested,
    }


def get_status(run: Run) -> RunStatus:
    with SqliteSaver.from_conn_string(str(run.checkpoint_path)) as saver:
        return _status(run, build_graph(checkpointer=saver))
