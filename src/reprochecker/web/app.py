"""Local web interface (FastAPI + Jinja + htmx).

Thin layer over `reprochecker.runtime`: every action the UI offers is also a
CLI command. Long steps run in worker processes (`web.worker`); pages poll
the run's manifest. Meant to be served on 127.0.0.1 only (`reprochecker ui`).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
import tempfile
from pathlib import Path

import markdown
import pandas as pd
import yaml
from markupsafe import Markup
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .. import __version__, runtime
from ..agents import AgentConfigError, load_agents
from ..agents.registry import _strip_frontmatter
from ..config import STAGES, RunConfig, default_runs_dir
from ..definitions import DefinitionsError, load_definitions
from ..masterlist import read_masterlist
from ..runs import Run, sha256_file
from ..stages.scopus import lint_query, normalize_query
from ..tracing import summarize_usage
from . import reports, study_editor, view
from .forms import build_fields, parse_form
from .dialogs import DialogUnavailable, pick_directory
from .registry import RunIndex
from .render import file_label, render_file
from .worker import InlineWorkers, Workers, log_tail

HERE = Path(__file__).parent
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
STUDY_FILES = {
    "definitions": ("definitions.yaml", "Study text, label classes and output schemas"),
    "agents": ("agents.yaml", "Agent prompts and models"),
    "domain_reference": ("domain_reference.md", "Domain background for the agents"),
}
QUERY_GATES = ("waiting_review:build_query", "waiting_review:scopus_search")
TEXT_SUFFIXES = {".txt", ".md", ".yaml", ".yml", ".json", ".jsonl", ".log"}


def _lists_need_blank_line(text: str) -> str:
    """Markdown needs a blank line before a list; many hand-written files leave it out."""
    item = r"[ \t]*(?:[-*+]|\d+\.)[ \t]"
    return re.sub(rf"(?m)^((?!{item}).*\S.*)\n({item})", r"\1\n\n\2", text)


def create_app(runs_dir: Path | None = None, inline: bool = False, directory_picker=None) -> FastAPI:
    runs_dir = Path(runs_dir or default_runs_dir())
    runs_dir.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="ReproChecker", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(version=__version__, STAGES=STAGES)
    templates.env.filters["file_label"] = file_label
    workers = InlineWorkers() if inline else Workers()
    index_ = RunIndex(runs_dir)
    picker = directory_picker or pick_directory

    def card(run: Run, external: bool) -> dict:
        ov = runtime.overview(run)
        ov["active"] = workers.active(run)
        if ov["active"]:
            ov["pending_gate"] = None
        _, state_class, state_label = view.run_state(ov)
        return {"name": run.root.name, "created_at": ov["created_at"], "state_class": state_class,
                "state_label": state_label, "stops": view.mini_stops(ov), "request": run.description,
                "external": external}

    def recent_runs(limit: int = 8) -> list[dict]:
        return [card(r, ext) for r, ext in index_.runs()[:limit]]

    templates.env.globals["recent_runs"] = recent_runs

    def render(request: Request, template: str, **ctx):
        return templates.TemplateResponse(request, template, ctx)

    def open_run(name: str) -> Run:
        run = index_.find(name) if NAME_RE.match(name) else None
        if run is None:
            raise HTTPException(404, f"No run '{name}'")
        return run

    def run_view(run: Run) -> dict:
        ov = runtime.overview(run)
        ov["active"] = workers.active(run)
        if ov["active"]:
            ov["pending_gate"] = None
        try:
            ov["search"] = run.read_search()
        except (FileNotFoundError, ValueError) as e:
            ov["search"], ov["search_error"] = None, str(e)
        ov["error"] = next((s.get("error") for s in ov["stages"].values() if s.get("error")), None)
        ov["log"] = log_tail(run) if ov["status"] == "failed" else ""
        ov["finished"] = ov["status"] == "aborted" or (ov["status"] == "completed" and view.all_done(ov))
        cfg = run.config
        ov["pipeline"] = view.pipeline(ov, {s: cfg.gate_mode(s) for s in STAGES})
        ov["pipeline_index"] = {p["key"]: p["index"] for p in ov["pipeline"]}
        ov["done_count"] = sum(p["state"] == "done" for p in ov["pipeline"])
        ov["can_pause"] = view.can_pause(ov)
        try:
            class_labels = run.definitions().labels("ReproducibilityVerdict.status")
        except Exception:
            class_labels = []
        ov["funnel"] = view.funnel(ov, ov["search"], class_labels)
        ov["pdf_dir_setting"] = cfg.fulltext.pdf_dir or ""
        ov["restart_default"] = next((p["key"] for p in ov["pipeline"] if p["state"] != "done"), "screen_abstracts")
        ov["state_key"], ov["state_class"], ov["state_label"] = view.run_state(ov)
        stage = ov["state_key"].split(":", 1)[1] if ov["state_key"].startswith("review:") else ""
        ov["state_stage_label"] = view.LABELS.get(stage, stage)
        return ov

    def back(name: str, tab: str = "") -> RedirectResponse:
        return RedirectResponse(f"/runs/{name}{tab}", status_code=303)

    # ---------------------------------------------------------------- runs
    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return home(request)

    def home(request: Request, status_code: int = 200, **ctx):
        """The cover: the runs and the New-run form."""
        ctx.setdefault("form", {})
        ctx.setdefault("error", None)
        resp = render(request, "home.html", page="cover", cover_runs=[card(r, ext) for r, ext in index_.runs()], **ctx)
        resp.status_code = status_code
        return resp

    def new_page(request: Request, error: str | None = None, status_code: int = 200, form: dict | None = None):
        """The New-run form lives on the cover; errors are shown there with the values entered."""
        return home(request, status_code=status_code, error=error, form=form or {})

    @app.get("/new")
    def new():
        return RedirectResponse("/#new", status_code=303)

    @app.post("/api/browse-directory")
    async def browse_directory(request: Request):
        """Open the native directory picker on this machine and return the chosen path."""
        body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
        start = (body.get("start") or "").strip().strip('"')
        start = start if start and Path(start).expanduser().is_dir() else str(runs_dir)
        try:
            path = await run_in_threadpool(picker, start, "Choose a directory for the run")
        except DialogUnavailable as e:
            return JSONResponse({"path": None, "error": str(e)}, status_code=409)
        return JSONResponse({"path": path})

    @app.post("/runs")
    async def create(
        request: Request,
        request_text: str = Form("", alias="request"),
        name: str = Form(""),
        query: str = Form(""),
        source: str = Form(""),
        end_to_end: bool = Form(False),
        max_results: str = Form(""),
        definitions: UploadFile | None = None,
        agents: UploadFile | None = None,
        domain_reference: UploadFile | None = None,
        no_domain_reference: bool = Form(False),
        location: str = Form(""),
    ):
        form = {"request": request_text, "name": name, "query": query, "max_results": max_results,
                "location": location, "source": source}
        # The form sends the chosen start (`source`); only that one is used. A given query skips the
        # query builder entirely. Without `source`, either or both may be given.
        if source == "query":
            request_text = ""
            if not query.strip():
                return new_page(request, "Give the Scopus query to run.", 400, form)
        elif source == "request":
            query = ""
            if not request_text.strip():
                return new_page(request, "Describe what should be audited.", 400, form)
        elif not request_text.strip() and not query.strip():
            return new_page(request, "Describe what should be audited, or give a Scopus query.", 400, form)
        name = name.strip() or None
        if name and not NAME_RE.match(name):
            return new_page(request, "Run name may only contain letters, digits, '.', '_' and '-'.", 400, form)
        if name and index_.name_taken(name):
            return new_page(request, f"A run called '{name}' already exists.", 409, form)
        target = Path(location.strip().strip('"')).expanduser() if location.strip() else runs_dir
        cfg = RunConfig(end_to_end=end_to_end)
        cfg.scopus.max_results = int(max_results) if max_results.strip() else None
        if no_domain_reference:
            cfg.files.domain_reference = None
        with tempfile.TemporaryDirectory() as tmp:
            files = {}
            for key, upload in (("definitions", definitions), ("agents", agents), ("domain_reference", domain_reference)):
                if upload is not None and upload.filename:
                    path = Path(tmp) / f"{key}{Path(upload.filename).suffix}"
                    path.write_bytes(await upload.read())
                    files[key] = path
            try:
                target.mkdir(parents=True, exist_ok=True)
                run = runtime.create_run(
                    request_text.strip() or None, name=name, query=query.strip() or None, config=cfg, runs_dir=target,
                    definitions_file=files.get("definitions"), agents_file=files.get("agents"),
                    domain_reference=files.get("domain_reference"),
                )
            except FileExistsError:
                return new_page(request, "A run with that name already exists in that directory; choose another name.", 409, form)
            except OSError as e:
                return new_page(request, f"Cannot create the run directory there: {e.strerror}.", 400, form)
            except (AgentConfigError, DefinitionsError) as e:
                return new_page(request, "Study files do not validate:" + chr(10) + str(e), 422, form)
        index_.remember(run.root)
        workers.spawn(run, "advance")
        return back(run.root.name)

    # ---------------------------------------------------------------- one run
    @app.get("/runs/{name}", response_class=HTMLResponse)
    def run_page(request: Request, name: str):
        run = open_run(name)
        rv = run_view(run)
        return render(request, "run.html", run=rv, name=name, tab="overview", request_text=run.request,
                      feedback_stages=view.FEEDBACK_STAGES, query_only=not run.request, page_state=rv["state_key"])

    @app.get("/runs/{name}/status", response_class=HTMLResponse)
    def run_status(request: Request, name: str):
        return render(request, "_live.html", run=run_view(open_run(name)), name=name)

    @app.post("/runs/{name}/advance")
    def advance(name: str):
        run = open_run(name)
        if not workers.active(run):
            workers.spawn(run, "advance")
        return back(name)

    @app.post("/runs/{name}/decide")
    def decide(name: str, action: str = Form(...), feedback: str = Form(""),
               query: str | None = Form(None), pdf_dir: str | None = Form(None)):
        """Answer the pending review. Fields shown in the review form are saved before the decision."""
        if action not in ("approve", "rerun", "abort"):
            raise HTTPException(400, "Unknown action")
        run = open_run(name)
        if workers.active(run):
            return back(name)
        status = run.manifest["status"]
        if query is not None and status in QUERY_GATES:
            search = run.read_search()
            new = normalize_query(query)
            if new and new != search.get("query"):
                if status == "waiting_review:scopus_search" and action == "approve":
                    raise HTTPException(409, "The query was edited after the search. Choose Rerun stage to search "
                                             "with the edited query, or undo the edit to approve these results.")
                search.update(query=new, query_edited_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              query_warnings=lint_query(new))
                run.write_search(search)
                run.tracer.event("query_edited")
        if pdf_dir is not None and action != "abort":
            cfg = run.config
            value = pdf_dir.strip().strip('"') or None
            if value != cfg.fulltext.pdf_dir:
                cfg.fulltext.pdf_dir = value
                run.save_config(cfg)
                run.tracer.event("config_saved", field="fulltext.pdf_dir")
        workers.spawn(run, action, feedback.strip() or None if action == "rerun" else None)
        return back(name)

    @app.post("/runs/{name}/restart")
    def restart(name: str, stage: str = Form(...), redo_all: bool = Form(False), pdf_dir: str | None = Form(None)):
        """Run a finished (or stopped) run again from a stage."""
        run = open_run(name)
        if stage not in STAGES:
            raise HTTPException(400, "Unknown stage")
        if not workers.active(run):
            if pdf_dir is not None:
                cfg = run.config
                value = pdf_dir.strip().strip('"') or None
                if value != cfg.fulltext.pdf_dir:
                    cfg.fulltext.pdf_dir = value
                    run.save_config(cfg)
                    run.tracer.event("config_saved", field="fulltext.pdf_dir")
            workers.spawn(run, "restart", stage=stage, redo_all=redo_all)
        return back(name)

    @app.post("/runs/{name}/pause")
    def pause(name: str):
        run = open_run(name)
        if workers.active(run):
            runtime.pause(run)
        return back(name)

    @app.post("/runs/{name}/cancel")
    def cancel(name: str):
        runtime.cancel(open_run(name))
        return back(name)

    # ---------------------------------------------------------------- files
    @app.get("/runs/{name}/file", response_class=HTMLResponse)
    def view_file(request: Request, name: str, path: str):
        run = open_run(name)
        target = (run.root / path).resolve()
        if run.root not in target.parents or not target.is_file() or ".state" in target.parts:
            raise HTTPException(404)
        table = html = text = None
        if target.suffix == ".csv":
            df = pd.read_csv(target, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False, nrows=300)
            df = df.apply(lambda c: c.str.slice(0, 160))
            table = {"columns": [c.replace("_", " ") for c in df.columns], "rows": df.values.tolist()}
        elif target.suffix in TEXT_SUFFIXES:
            kind, content, _ = render_file(target)
            html, text = (content, None) if kind == "html" else (None, content)
        return render(request, "file.html", name=name, path=path, label=file_label(path), table=table, html=html,
                      text=text, markdown=target.suffix == ".md", tab="overview")

    # ---------------------------------------------------------------- study files
    def _validate(run: Run, which: str, content: str) -> str | None:
        """Validate edited study-file content without touching the run's files. Returns an error or None."""
        if which == "domain_reference":
            return None
        filename = STUDY_FILES[which][0]
        candidate = run.root / f".candidate.{filename}"  # same directory, so relative context files resolve
        candidate.write_text(content, encoding="utf-8")
        try:
            defs = load_definitions(candidate if which == "definitions" else run.definitions_path)
            load_agents(candidate if which == "agents" else run.agents_path, run.config, defs,
                        run.domain_reference_path)
            return None
        except (AgentConfigError, DefinitionsError) as e:
            return str(e)
        finally:
            candidate.unlink(missing_ok=True)

    def _study_path(run: Run, which: str) -> Path | None:
        if which == "definitions":
            return run.definitions_path
        if which == "agents":
            return run.agents_path
        return run.domain_reference_path

    def _read(path: Path | None) -> str:
        return path.read_text(encoding="utf-8") if path and path.exists() else ""

    def study_page(request: Request, run: Run, which: str, mode: str, *, text: str | None = None,
                   data: dict | None = None, base_hash: str | None = None, message: str | None = None,
                   error: str | None = None, dirty: bool = False, status_code: int = 200):
        path = _study_path(run, which)
        text = _read(path) if text is None else text
        ctx = dict(name=run.root.name, which=which, files=STUDY_FILES, mode=mode, tab="study", message=message,
                   error=error, dirty=dirty, disabled=path is None, active=workers.active(run),
                   base_hash=sha256_file(path) if base_hash is None and path else (base_hash or ""), content=text)
        if mode == "form" and which == "definitions":
            data = data if data is not None else (yaml.safe_load(text) or {})
            ctx["model"] = study_editor.definitions_model(data, _read(run.agents_path))
        elif mode == "form" and which == "agents":
            data = data if data is not None else (yaml.safe_load(text) or {})
            ctx["agents"] = study_editor.agents_model(data, yaml.safe_load(_read(run.definitions_path)) or {})
        elif mode == "view":
            ctx["html"] = Markup(markdown.markdown(_lists_need_blank_line(_strip_frontmatter(text)),
                                                   extensions=["tables", "fenced_code", "sane_lists"]))
        resp = render(request, "study.html", **ctx)
        resp.status_code = status_code
        return resp

    def _save(run: Run, which: str, content: str, base_hash: str) -> str | None:
        """Write a validated study file. Returns an error, or None when saved."""
        path = _study_path(run, which)
        if workers.active(run):
            return "The run is being processed; save again when it has stopped."
        if path is None:
            return "This run has no domain reference (run.yaml -> files.domain_reference)."
        if (sha256_file(path) or "") != base_hash:
            return "The file changed on disk since you opened it. Reload the page to see the current version."
        path.write_text(content, encoding="utf-8")
        run.tracer.event("study_file_saved", file=path.name)
        return None

    @app.get("/runs/{name}/study/{which}", response_class=HTMLResponse)
    def study(request: Request, name: str, which: str, saved: bool = False, mode: str | None = None):
        if which not in STUDY_FILES:
            raise HTTPException(404)
        run = open_run(name)
        default = "view" if which == "domain_reference" else "form"
        mode = mode if mode in ("form", "view", "text") else default
        if which == "domain_reference" and mode == "form":
            mode = "view"
        return study_page(request, run, which, mode, message="Saved." if saved else None)

    @app.post("/runs/{name}/study/{which}/form", response_class=HTMLResponse)
    async def study_form(request: Request, name: str, which: str):
        """Structured editor: save, validate, or add/remove an item (re-rendered, not saved yet)."""
        if which not in ("definitions", "agents"):
            raise HTTPException(404)
        run = open_run(name)
        form = {k: v for k, v in (await request.form()).items() if isinstance(v, str)}
        action, base_hash = form.pop("action", "validate"), form.pop("base_hash", "")
        path = _study_path(run, which)
        original_text = _read(path)
        original = yaml.safe_load(original_text) or {}
        if which == "definitions":
            data = study_editor.definitions_from_form(form, original)
            if action not in ("save", "validate"):
                study_editor.apply_definitions_action(data, action)
                return study_page(request, run, which, "form", data=data, base_hash=base_hash, dirty=True)
            problems = study_editor.check_definitions(data, _read(run.agents_path))
        else:
            try:
                data = study_editor.agents_from_form(form, original)
            except ValueError as e:
                return study_page(request, run, which, "form", base_hash=base_hash, error=f"Invalid value: {e}",
                                  status_code=422)
            problems = []
        content = study_editor.dump(data, study_editor.header_comment(original_text))
        error = "\n".join(problems) or _validate(run, which, content)
        if not error and action == "save":
            error = _save(run, which, content, base_hash)
            if not error:
                return RedirectResponse(f"/runs/{name}/study/{which}?saved=1", status_code=303)
        return study_page(request, run, which, "form", data=data, base_hash=base_hash, dirty=True, error=error,
                          message=None if error else "Valid. Not saved yet.", status_code=422 if error else 200)

    @app.post("/runs/{name}/study/{which}", response_class=HTMLResponse)
    def save_study(request: Request, name: str, which: str, content: str = Form(""), base_hash: str = Form(""),
                   action: str = Form("validate"), mode: str = Form("text")):
        """Text editing (advanced mode, and the domain reference)."""
        if which not in STUDY_FILES:
            raise HTTPException(404)
        run = open_run(name)
        content = content.replace("\r\n", "\n")
        error = _validate(run, which, content)
        if not error and action == "save":
            error = _save(run, which, content, base_hash)
            if not error:
                back_mode = "view" if which == "domain_reference" else mode
                return RedirectResponse(f"/runs/{name}/study/{which}?saved=1&mode={back_mode}", status_code=303)
        return study_page(request, run, which, mode, text=content, base_hash=base_hash, error=error,
                          message=None if error else "Valid. Not saved yet.", dirty=True)

    @app.post("/runs/{name}/study/{which}/upload", response_class=HTMLResponse)
    async def upload_study(request: Request, name: str, which: str, file: UploadFile, base_hash: str = Form("")):
        """Replace a study file with an uploaded one (validated first; the old file is kept as a backup)."""
        if which not in STUDY_FILES:
            raise HTTPException(404)
        run = open_run(name)
        content = (await file.read()).decode("utf-8", errors="replace").replace("\r\n", "\n")
        mode = "view" if which == "domain_reference" else "form"
        error = _validate(run, which, content)
        if error:
            return study_page(request, run, which, mode, error=f"The uploaded file does not validate:\n{error}",
                              status_code=422)
        path = _study_path(run, which)
        if path is not None and not workers.active(run):
            run.backup(path)
        error = _save(run, which, content, sha256_file(path) or "" if path else "")
        if error:
            return study_page(request, run, which, mode, error=error, status_code=409)
        return RedirectResponse(f"/runs/{name}/study/{which}?saved=1", status_code=303)

    # ---------------------------------------------------------------- config
    @app.get("/runs/{name}/config", response_class=HTMLResponse)
    def config(request: Request, name: str, saved: bool = False):
        run = open_run(name)
        return render(request, "config.html", name=name, fields=build_fields(run.config), error=None,
                      message="Saved." if saved else None, tab="config")

    @app.post("/runs/{name}/config", response_class=HTMLResponse)
    async def save_config(request: Request, name: str):
        run = open_run(name)
        form = dict(await request.form())
        fields = build_fields(run.config)
        try:
            new = RunConfig.model_validate(parse_form(fields, form))
        except Exception as e:
            return render(request, "config.html", name=name, fields=fields, error=str(e), message=None,
                          tab="config")
        run.save_config(new)
        run.tracer.event("config_saved")
        return RedirectResponse(f"/runs/{name}/config?saved=1", status_code=303)

    # ---------------------------------------------------------------- usage / trace
    @app.get("/runs/{name}/usage", response_class=HTMLResponse)
    def usage(request: Request, name: str):
        run = open_run(name)
        trace = run.root / "logs" / "trace.jsonl"
        events = []
        if trace.exists():
            for line in trace.read_text(encoding="utf-8").splitlines()[-200:]:
                rec = json.loads(line)
                events.append({"ts": rec.pop("ts", ""), "event": rec.pop("event", ""),
                               "detail": json.dumps(rec, ensure_ascii=False)[:300]})
        return render(request, "usage.html", name=name, totals=summarize_usage(trace), events=events[::-1],
                      tab="usage")

    # ---------------------------------------------------------------- per-paper reports
    @app.get("/runs/{name}/reports", response_class=HTMLResponse)
    def reports_page(request: Request, name: str):
        run = open_run(name)
        directory = run.definitions().report.directory if run.definitions().report else ""
        df = read_masterlist(run.scopus_csv) if run.scopus_csv.exists() else pd.DataFrame(columns=["EID"])
        cards = [reports.card(run.root, directory, df, eid) for eid in reports.list_reports(run.root, directory)]
        return render(request, "reports.html", name=name, cards=cards, tab="reports")

    @app.get("/runs/{name}/reports/{eid}", response_class=HTMLResponse)
    def report_body(request: Request, name: str, eid: str):
        run = open_run(name)
        defs = run.definitions()
        report = reports.load_report(run.root, defs.report.directory, eid) if defs.report else None
        if report is None:
            raise HTTPException(404)
        return render(request, "_report_body.html", report=report)

    return app
