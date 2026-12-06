"""Run one unit of work per paper over the masterlist.

Every per-paper stage works the same way:
- choose the eligible rows of `scopus_search.csv`;
- skip those already processed whose inputs have not changed since (per-stage
  input fingerprints in `.state/fingerprints.json`), unless the stage is rerun;
- process the rest in parallel (`papers.concurrency`), retrying each paper
  (`papers.max_retries_per_paper`) before flagging it FAILED in the masterlist;
- write results back as columns, periodically, so progress survives a crash
  and a cancel stops at the next paper. A pause starts no further papers, waits
  for those in progress and saves them.

A rerun of a stage first discards its fingerprints, so that when the pass is
paused or cancelled, continuing it processes only the papers it has not redone.
"""

from __future__ import annotations

import contextvars
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from ..masterlist import CONTROL_COLUMNS, row_fingerprint, set_values, write_masterlist
from ..runs import Run, RunCancelled

Work = Callable[[pd.Series], dict[str, str]]
# Running counts for the progress display: (masterlist, EIDs finished in this pass) -> {name: count}.
Counts = Callable[[pd.DataFrame, set[str]], dict]


@dataclass
class PaperStats:
    total: int = 0          # papers that needed processing
    done: int = 0
    failed: dict[str, str] = field(default_factory=dict)  # EID -> error
    skipped: int = 0        # eligible but unchanged since last processed


def select(df: pd.DataFrame, run: Run, stage: str, eligible: pd.Series, input_columns: list[str],
           result_column: str, rerun: bool) -> tuple[list[str], dict[str, str], int]:
    """EIDs to process, their current input fingerprints, and how many were skipped as unchanged."""
    if rerun and not run.redo_open(stage):  # a new redo pass, not the continuation of one
        redo = {str(e).strip() for e in df.loc[eligible, "EID"]}
        run.save_fingerprints(stage, {e: f for e, f in run.fingerprints(stage).items() if e not in redo})
        run.open_redo(stage)
    previous = run.fingerprints(stage)
    todo, fps, skipped = [], {}, 0
    for _, row in df[eligible].iterrows():
        eid = str(row["EID"]).strip()
        fp = row_fingerprint(row, input_columns)
        fps[eid] = fp
        has_result = bool(str(row.get(result_column, "")).strip())
        failed_here = row.get("RC_Status") == "FAILED" and row.get("RC_Failed_Stage") == stage
        if not has_result or failed_here or previous.get(eid) != fp:
            todo.append(eid)
        else:
            skipped += 1
    return todo, fps, skipped


def _with_retries(work: Work, row: pd.Series, retries: int) -> dict[str, str]:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return work(row)
        except RunCancelled:
            raise
        except Exception as e:  # noqa: BLE001 - any failure is retried, then reported per paper
            last = e
            if attempt < retries:
                time.sleep(min(2 ** attempt, 20))
    raise last  # type: ignore[misc]


def process(run: Run, stage: str, df: pd.DataFrame, todo: list[str], fps: dict[str, str], work: Work,
            unit: str = "papers", save_every: int = 10, counts: Counts | None = None,
            kept: int = 0) -> PaperStats:
    """Process `todo` papers in parallel and write the results into `df` (and the masterlist).

    `counts`, if given, is reported with each progress update so pages can show the stage's
    figures as they grow, instead of those of the previous pass. `kept` is the number of
    eligible papers whose earlier result stands.
    """
    cfg = run.config.papers
    stats = PaperStats(total=len(todo), skipped=kept)
    rows = {str(r["EID"]).strip(): r for _, r in df.iterrows()}
    fingerprints = run.fingerprints(stage)
    last_save = time.monotonic()
    finished_eids: set[str] = set()

    def report() -> None:
        run.stage_progress(stage, stats.done, stats.total, failed=len(stats.failed), unit=unit,
                           counts=counts(df, finished_eids) if counts else None, kept=kept)

    def save() -> None:
        write_masterlist(df, run.scopus_csv)
        run.save_fingerprints(stage, fingerprints)
        report()

    report()
    pending: dict[Future, str] = {}
    queue = list(todo)
    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        try:
            while queue or pending:
                while queue and len(pending) < cfg.concurrency and not run.pause_requested:
                    eid = queue.pop(0)
                    ctx = contextvars.copy_context()  # keeps the graph's callbacks (tracing) in the worker
                    pending[pool.submit(ctx.run, _with_retries, work, rows[eid], cfg.max_retries_per_paper)] = eid
                if not pending:  # paused, and the papers that were in progress are in
                    run.check_cancel()
                    run.check_pause()
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in finished:
                    eid = pending.pop(fut)
                    try:
                        values = fut.result()
                    except RunCancelled:
                        raise
                    except Exception as e:  # noqa: BLE001
                        stats.failed[eid] = f"{type(e).__name__}: {e}"
                        set_values(df, eid, {"RC_Status": "FAILED", "RC_Failed_Stage": stage,
                                             "RC_Error": " ".join(str(e).split())[:500]})
                        run.tracer.event("paper_failed", stage=stage, eid=eid, error=repr(e)[:500])
                    else:
                        if df.loc[df["EID"].str.strip() == eid, "RC_Failed_Stage"].eq(stage).any():
                            values = {**values, **{c: "" for c in CONTROL_COLUMNS}}
                        set_values(df, eid, values)
                        fingerprints[eid] = fps.get(eid, "")
                    finished_eids.add(eid)
                    stats.done += 1
                if stats.done % save_every == 0 or time.monotonic() - last_save > 20:
                    save()
                    last_save = time.monotonic()
                run.check_cancel()
        except BaseException:
            for fut in pending:
                fut.cancel()
            save()
            raise
    save()
    return stats
