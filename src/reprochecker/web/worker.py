"""Run pipeline steps outside the web server.

Each step (`run`, `approve`, `rerun`, `abort`) is the CLI command executed
in its own process, so a long stage survives page reloads. The process
holds the run's lock while it works; the UI polls the manifest. Output goes
to `<run>/logs/worker.log`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone

from ..runs import Run

COMMANDS = {"advance": ["run"], "approve": ["approve"], "rerun": ["rerun"], "abort": ["abort"],
            "restart": ["restart"]}


class Workers:
    """Processes started by this server, by run directory name."""

    def __init__(self):
        self._procs: dict[str, subprocess.Popen] = {}

    def spawn(self, run: Run, command: str, feedback: str | None = None, stage: str | None = None,
              redo_all: bool = False) -> None:
        args = [sys.executable, "-m", "reprochecker.cli", *COMMANDS[command], str(run.root)]
        if command == "rerun" and feedback:
            args += ["--feedback", feedback]
        if command == "restart":
            args += ["--from", stage] + (["--all"] if redo_all else [])
        log = (run.root / "logs" / "worker.log").open("a", encoding="utf-8")
        log.write(f"\n=== {datetime.now(timezone.utc).isoformat(timespec='seconds')} {command} ===\n")
        log.flush()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._procs[run.root.name] = subprocess.Popen(
            args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags, cwd=os.getcwd(), env=os.environ.copy(),
        )

    def active(self, run: Run) -> bool:
        """A worker for this run is alive (also covers the moment before it takes the lock)."""
        proc = self._procs.get(run.root.name)
        return (proc is not None and proc.poll() is None) or run.is_busy()


class InlineWorkers(Workers):
    """Runs steps synchronously in-process (tests)."""

    def spawn(self, run: Run, command: str, feedback: str | None = None, stage: str | None = None,
              redo_all: bool = False) -> None:
        from .. import runtime

        try:
            if command == "advance":
                runtime.advance(run)
            elif command == "restart":
                runtime.restart(run, stage, redo_all)
            else:
                runtime.decide(run, command, feedback)
        except Exception as e:  # recorded in the manifest by runtime; keep the server alive
            (run.root / "logs" / "worker.log").open("a", encoding="utf-8").write(f"{e!r}\n")


def log_tail(run: Run, lines: int = 40) -> str:
    p = run.root / "logs" / "worker.log"
    if not p.exists():
        return ""
    return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
