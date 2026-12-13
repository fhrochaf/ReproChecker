"""Run directories.

A run is a self-contained directory; the files in it are the source of truth
(the checkpoint only tracks *where* the pipeline is):

    runs/<name>/
      run.yaml            RunConfig (editable)
      agents.yaml         agent prompts / models (editable)
      definitions.yaml    study text, label classes with definitions, output schemas (editable)
      domain_reference.md domain background for agents (user-provided or template)
      request.md          the request (absent when the run started from a query)
      manifest.json       run id, stage status, output hashes, gate decisions
      scopus_search.csv   the masterlist: one row per paper; every stage adds its columns here
      dataset_access_reference.json   how each dataset can be obtained (research_datasets)
      analysis_passes.jsonl   each analyzer pass's own output, one line per analysed paper (analyze_papers)
      summary.json        corpus flow and class counts (export)
      01_search/          search_metadata.json (request, query, retrievals), scopus_raw.jsonl
      pdfs/               full texts, <EID>.pdf (only when no publications directory is configured)
      logs/trace.jsonl    LLM calls, tokens, events
      .state/             checkpoint, per-stage input fingerprints, lock

Everything a run needs lives in its directory, so a run can be moved, archived
or shared as a unit and continued wherever it is opened.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from .config import STAGES, RunConfig, default_runs_dir
from .tracing import Tracer

# Stages that keep files in a subdirectory; all others work on the masterlist at the run root.
STAGE_DIRS = {"build_query": "01_search", "scopus_search": "01_search"}
RUN_SUBDIRS = ["01_search", "logs"]


class RunBusy(RuntimeError):
    """Another process is advancing this run."""


class RunCancelled(RuntimeError):
    """A cancel was requested; the current stage stopped at a safe point."""


class RunPaused(RuntimeError):
    """A pause was requested; the work in progress was finished and saved."""


def _retry_io(fn, attempts: int = 20, delay: float = 0.05):
    # Windows refuses to replace/read a file another process has open for a moment.
    for i in range(attempts):
        try:
            return fn()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "run"


# Packaged templates copied into new runs (target name -> template file).
TEMPLATES = {
    "agents.yaml": "agents.yaml",
    "definitions.yaml": "definitions.yaml",
    "domain_reference.md": "lsm_domain_reference.md",
}


def copy_templates(dest: Path, overrides: dict[str, Path | None] | None = None) -> None:
    """Write the run's study files: a user-provided file for a target if given, else the packaged template."""
    overrides = overrides or {}
    pkg = resources.files("reprochecker.templates")
    for target, template in TEMPLATES.items():
        src = overrides.get(target)
        text = Path(src).read_text(encoding="utf-8") if src else pkg.joinpath(template).read_text(encoding="utf-8")
        (dest / target).write_text(text, encoding="utf-8")


class Run:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        if not (self.root / "manifest.json").exists():
            raise FileNotFoundError(f"Not a run directory (no manifest.json): {self.root}")
        self._lock = threading.Lock()
        self._config: RunConfig | None = None
        self._tracer: Tracer | None = None

    # ---- creation / lookup ------------------------------------------
    @classmethod
    def create(
        cls,
        request: str | None = None,
        name: str | None = None,
        runs_dir: Path | None = None,
        config: RunConfig | None = None,
        query: str | None = None,
        agents_file: Path | None = None,
        definitions_file: Path | None = None,
        domain_reference: Path | None = None,
    ) -> "Run":
        """Create a run directory. The three study files default to the packaged example templates.

        The request only feeds the query builder; with a query given it may be left out.
        """
        request = (request or "").strip()
        from .stages.scopus import normalize_query

        query = normalize_query(query or "") or None
        if not request and not query:
            raise ValueError("Give a request (to build the Scopus query from) or a Scopus query.")
        runs_dir = Path(runs_dir or default_runs_dir())
        if not name:
            base = f"{datetime.now():%Y-%m-%d_%H%M%S}"
            name, n = base, 1
            while (runs_dir / name).exists():  # two runs started within the same second
                n += 1
                name = f"{base}-{n}"
        root = runs_dir / name
        if root.exists():
            raise FileExistsError(f"Run directory already exists: {root}")
        root.mkdir(parents=True)
        for d in RUN_SUBDIRS:
            (root / d).mkdir()

        config = config or RunConfig()
        config.save(root / "run.yaml")
        # Files are copied into the run so it stays self-contained; run.yaml points to these copies.
        copy_templates(root, {
            "agents.yaml": agents_file,
            "definitions.yaml": definitions_file,
            "domain_reference.md": domain_reference,
        })
        config.files.agents, config.files.definitions = "agents.yaml", "definitions.yaml"
        if config.files.domain_reference:
            config.files.domain_reference = "domain_reference.md"
        config.save(root / "run.yaml")
        if request:
            (root / "request.md").write_text(request + "\n", encoding="utf-8")
        created_at = _now()
        search = {
            "request": request or None,
            "request_created_at": created_at,
            # A query given up front skips the query-builder LLM.
            "query": query,
            "query_source": "provided" if query else None,
            "query_rationale": None,
            "retrievals": [],
        }
        (root / "01_search" / "search_metadata.json").write_text(
            json.dumps(search, indent=2, ensure_ascii=False), encoding="utf-8")

        from . import __version__

        manifest = {
            "run_id": (run_id := uuid.uuid4().hex),
            "thread_id": run_id,
            "name": name,
            "created_at": created_at,
            "reprochecker_version": __version__,
            "status": "created",
            "stages": {s: {"status": "pending"} for s in STAGES},
            "gates": [],
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return cls(root)

    @classmethod
    def open(cls, name_or_path: str | Path, runs_dir: Path | None = None) -> "Run":
        p = Path(name_or_path)
        if not p.exists():
            p = Path(runs_dir or default_runs_dir()) / str(name_or_path)
        return cls(p)

    @staticmethod
    def list_runs(runs_dir: Path | None = None) -> list["Run"]:
        runs_dir = Path(runs_dir or default_runs_dir())
        if not runs_dir.exists():
            return []
        return [Run(p) for p in sorted(runs_dir.iterdir()) if (p / "manifest.json").exists()]

    # ---- paths --------------------------------------------------------
    def stage_dir(self, stage: str) -> Path:
        return self.root / STAGE_DIRS.get(stage, ".")

    @property
    def search_path(self) -> Path:
        """`search_metadata.json`: request, query (editable at the first gate) and every retrieval."""
        return self.root / "01_search" / "search_metadata.json"

    def read_search(self) -> dict[str, Any]:
        try:
            return _retry_io(lambda: json.loads(self.search_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise ValueError(f"{self.search_path} is not valid JSON (edited by hand?): {e}") from e

    def write_search(self, data: dict[str, Any]) -> None:
        tmp = self.search_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        _retry_io(lambda: tmp.replace(self.search_path))

    @property
    def query(self) -> str | None:
        q = self.read_search().get("query")
        return q.strip() if isinstance(q, str) and q.strip() else None

    @property
    def scopus_csv(self) -> Path:
        """The masterlist (run root; runs created before it moved keep it in 01_search/)."""
        legacy = self.root / "01_search" / "scopus_search.csv"
        current = self.root / "scopus_search.csv"
        return legacy if legacy.exists() and not current.exists() else current

    @property
    def pdf_dir(self) -> Path:
        """The configured publications directory, or pdfs/ in the run directory."""
        configured = (self.config.fulltext.pdf_dir or "").strip().strip('"')
        d = self.resolve(configured) if configured else self.root / "pdfs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def dataset_reference_path(self) -> Path:
        return self.root / "dataset_access_reference.json"

    @property
    def analysis_passes_path(self) -> Path:
        return self.root / "analysis_passes.jsonl"

    @property
    def summary_path(self) -> Path:
        return self.root / "summary.json"

    @property
    def thread_id(self) -> str:
        m = self.manifest
        return m.get("thread_id") or m["run_id"]

    # ---- per-stage input fingerprints (which papers changed since a stage processed them)
    @property
    def _fingerprints_path(self) -> Path:
        return self._state_dir / "fingerprints.json"

    def fingerprints(self, stage: str) -> dict[str, str]:
        try:
            return json.loads(self._fingerprints_path.read_text(encoding="utf-8")).get(stage, {})
        except (FileNotFoundError, ValueError):
            return {}

    def save_fingerprints(self, stage: str, values: dict[str, str]) -> None:
        try:
            data = json.loads(self._fingerprints_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            data = {}
        data[stage] = values
        self._fingerprints_path.write_text(json.dumps(data), encoding="utf-8")

    @property
    def request(self) -> str:
        """The natural-language request ("" when the run was started from a query)."""
        p = self.root / "request.md"
        return p.read_text(encoding="utf-8").strip() if p.exists() else ""

    @property
    def description(self) -> str:
        """What the run is about, for display: the request, or else the query."""
        if self.request:
            return self.request
        try:
            return self.query or ""
        except (FileNotFoundError, ValueError):
            return ""

    # ---- config / agents / tracer ------------------------------------
    @property
    def config(self) -> RunConfig:
        # Re-read on every access so edits made while paused take effect.
        return RunConfig.load(self.root / "run.yaml")

    def save_config(self, config: RunConfig) -> None:
        config.save(self.root / "run.yaml")

    def resolve(self, rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    @property
    def agents_path(self) -> Path:
        return self.resolve(self.config.files.agents)

    @property
    def definitions_path(self) -> Path:
        return self.resolve(self.config.files.definitions)

    @property
    def domain_reference_path(self) -> Path | None:
        rel = self.config.files.domain_reference
        return self.resolve(rel) if rel else None

    def definitions(self):
        from .definitions import load_definitions

        return load_definitions(self.definitions_path)

    def agents(self):
        from .agents import load_agents

        return load_agents(self.agents_path, self.config, self.definitions(), self.domain_reference_path)

    @property
    def tracer(self) -> Tracer:
        if self._tracer is None:
            cfg = self.config.tracing
            self._tracer = Tracer(self.root / "logs" / "trace.jsonl", cfg.enabled, cfg.log_prompts)
        return self._tracer

    @property
    def checkpoint_path(self) -> Path:
        state_dir = self.root / ".state"
        state_dir.mkdir(exist_ok=True)
        return state_dir / "checkpoint.sqlite"

    # ---- manifest -----------------------------------------------------
    @property
    def manifest(self) -> dict[str, Any]:
        return _retry_io(lambda: json.loads((self.root / "manifest.json").read_text(encoding="utf-8")))

    def _write_manifest(self, m: dict[str, Any]) -> None:
        tmp = self.root / "manifest.json.tmp"
        tmp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        _retry_io(lambda: tmp.replace(self.root / "manifest.json"))

    # ---- concurrency / control ------------------------------------------
    @property
    def _state_dir(self) -> Path:
        d = self.root / ".state"
        d.mkdir(exist_ok=True)
        return d

    @contextmanager
    def lock(self):
        """Exclusive right to advance the run (held by one process; released if it dies)."""
        lock = FileLock(str(self._state_dir / "run.lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout:
            raise RunBusy(f"Run '{self.root.name}' is already being processed.") from None
        try:
            yield
        finally:
            lock.release()

    def is_busy(self) -> bool:
        lock = FileLock(str(self._state_dir / "run.lock"))
        try:
            lock.acquire(timeout=0)
        except Timeout:
            return True
        lock.release()
        return False

    @property
    def _cancel_flag(self) -> Path:
        return self._state_dir / "cancel_requested"

    def request_cancel(self) -> None:
        self._cancel_flag.write_text(_now(), encoding="utf-8")

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_flag.exists()

    def clear_cancel(self) -> None:
        self._cancel_flag.unlink(missing_ok=True)

    def check_cancel(self) -> None:
        """Called by stages between units of work."""
        if self._cancel_flag.exists():
            raise RunCancelled(f"Cancelled: {self.root.name}")

    @property
    def _pause_flag(self) -> Path:
        return self._state_dir / "pause_requested"

    def request_pause(self) -> None:
        self._pause_flag.write_text(_now(), encoding="utf-8")

    @property
    def pause_requested(self) -> bool:
        return self._pause_flag.exists()

    def clear_pause(self) -> None:
        self._pause_flag.unlink(missing_ok=True)

    def check_pause(self) -> None:
        """Called by stages once the work in progress is saved and more remains."""
        if self.pause_requested:
            raise RunPaused(f"Paused: {self.root.name}")

    # ---- redo passes (a pass that processes everything again, and may be paused halfway)
    def redo_open(self, stage: str) -> bool:
        """A redo pass of `stage` has started and not finished: continuing it keeps what it has done."""
        return bool(self.manifest["stages"][stage].get("redo_open"))

    def open_redo(self, stage: str) -> None:
        """Call after discarding the stage's earlier progress. `stage_finished` closes the pass."""
        self.update_manifest(lambda m: m["stages"][stage].__setitem__("redo_open", True))

    def stage_progress(self, stage: str, done: int, total: int | None = None, failed: int = 0,
                       unit: str = "items", counts: dict | None = None, kept: int = 0) -> None:
        progress = {"done": done, "total": total, "failed": failed, "unit": unit, "updated_at": _now()}
        if kept:
            progress["kept"] = kept  # results already there, which this pass does not redo
        if counts is not None:
            progress["counts"] = counts  # the stage's figures so far, shown while it runs
        self.update_manifest(lambda m: m["stages"][stage].__setitem__("progress", progress))

    def update_manifest(self, fn) -> dict[str, Any]:
        with self._lock:
            m = self.manifest
            fn(m)
            self._write_manifest(m)
            return m

    @property
    def run_id(self) -> str:
        return self.manifest["run_id"]

    def set_status(self, status: str) -> None:
        self.update_manifest(lambda m: m.__setitem__("status", status))

    def stage_started(self, stage: str) -> None:
        self.check_pause()  # a pause requested between stages: do not begin the next one

        def fn(m):  # a run made before the stage existed has no entry for it yet
            m["stages"].setdefault(stage, {}).update(status="running", started_at=_now())
            m["stages"][stage].pop("progress", None)
            m["stages"][stage].pop("error", None)
            m["status"] = "running"
        self.update_manifest(fn)
        self.tracer.event("stage_start", stage=stage)

    def stage_finished(self, stage: str, outputs: list[Path], **extra: Any) -> None:
        hashes = {str(p.relative_to(self.root)).replace("\\", "/"): sha256_file(p) for p in outputs}

        def fn(m):
            m["stages"][stage].update(status="done", finished_at=_now(), outputs=hashes, **extra)
            m["stages"][stage].pop("redo_open", None)
        self.update_manifest(fn)
        self.tracer.event("stage_end", stage=stage, outputs=hashes, **extra)

    def edited_outputs(self, stage: str) -> list[str]:
        """Output files changed on disk since the stage wrote them (i.e. edited by a human)."""
        recorded = self.manifest["stages"][stage].get("outputs", {})
        return [rel for rel, h in recorded.items() if sha256_file(self.root / rel) != h]

    def record_gate(self, stage: str, action: str, feedback: str | None = None, mode: str = "review") -> None:
        edited = self.edited_outputs(stage)
        entry = {"stage": stage, "action": action, "mode": mode, "feedback": feedback, "edited": edited, "at": _now()}
        self.update_manifest(lambda m: m["gates"].append(entry))
        self.tracer.event("gate", **entry)

    def feedback_history(self, stage: str) -> list[str]:
        """Feedback given with each rerun of `stage`, oldest first."""
        return [g["feedback"] for g in self.manifest["gates"]
                if g["stage"] == stage and g["action"] == "rerun" and (g.get("feedback") or "").strip()]

    def stacked_feedback(self, stage: str) -> str:
        """All feedback for `stage` as one text for the agent: later feedback adds to earlier, it does not replace it."""
        items = self.feedback_history(stage)
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        lines = "\n".join(f"{i}. {t.strip()}" for i, t in enumerate(items, 1))
        return f"Reviewer feedback so far, oldest first; apply all of it (later points refine earlier ones):\n{lines}"

    def backup(self, path: Path) -> Path | None:
        """Copy `path` aside before a stage overwrites it."""
        if not path.exists():
            return None
        dest = path.with_name(f"{path.stem}.{datetime.now():%Y%m%d-%H%M%S}.bak{path.suffix}")
        shutil.copy2(path, dest)
        return dest
