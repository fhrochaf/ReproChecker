"""Graph state.

Deliberately small: the run directory holds the data, the state only holds the
pointer to it plus pending human instructions. That keeps checkpoints tiny
and means human edits to files between runs are always picked up.
"""

from __future__ import annotations

from typing import TypedDict


class RunState(TypedDict, total=False):
    run_dir: str
    # stage -> reviewer feedback for a requested rerun. Presence of the key
    # means "rerun this stage"; the stage removes its key when it consumes it.
    feedback: dict[str, str]
    # Stage to start at (continuing a finished run when stages were added since).
    start_at: str


class GateDecision(TypedDict, total=False):
    action: str  # "approve" | "rerun" | "abort"
    feedback: str | None
