"""`reprochecker` command line.

    reprochecker new "Journal articles proposing methods for X, 2020-2025" --name my_run
    reprochecker status my_run
    reprochecker approve my_run              # after reviewing/editing the stage outputs
    reprochecker rerun my_run -f "also include Y"
    reprochecker run my_run                  # continue after a crash
    reprochecker config my_run --set scopus.max_results=50 --set end_to_end=true
    reprochecker usage my_run
    reprochecker pause my_run                # finish the work in progress and stop (resume with `run`)
    reprochecker cancel my_run               # stop the running stage at its next safe point
    reprochecker ui                          # local web interface
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
import yaml

from . import runtime
from .config import RunConfig
from .runs import Run, RunBusy
from .tracing import summarize_usage

app = typer.Typer(help="ReproChecker: assess whether published methods can potentially be reproduced.",
                  no_args_is_help=True)
RunsDir = typer.Option(None, "--runs-dir", envvar="REPROCHECKER_RUNS_DIR", help="Directory holding run directories.")


def _print_status(s: runtime.RunStatus) -> None:
    typer.echo(f"Run {s.name}: {s.status}")
    for stage, st in s.stages.items():
        typer.echo(f"  {stage:<18} {st}")
    if s.pending_gate:
        g = s.pending_gate
        typer.secho(f"\nWaiting for review after '{g['stage']}':", fg="yellow")
        for o in g.get("outputs", []):
            typer.echo(f"  - {o}")
        typer.echo("Edit the files if needed, then: approve | rerun [-f FEEDBACK] | abort")
    for w in s.query_warnings:
        typer.secho(f"\nQuery warning: {w}", fg="red")


def _guard(fn, *args):
    try:
        return fn(*args)
    except RunBusy as e:
        typer.secho(str(e), fg="red")
        raise typer.Exit(2)


def _open(run: str, runs_dir: Optional[Path]) -> Run:
    try:
        return Run.open(run, runs_dir)
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e))


@app.command()
def new(
    request: Optional[str] = typer.Argument(None, help="Description of the literature to audit (not needed with --query)."),
    name: Optional[str] = typer.Option(None, help="Run directory name (default: date and time)."),
    query: Optional[str] = typer.Option(None, help="Use this Scopus query instead of generating one."),
    end_to_end: bool = typer.Option(False, "--end-to-end", help="Run all stages without review gates."),
    max_results: Optional[int] = typer.Option(None, help="Cap the number of Scopus records."),
    definitions: Optional[Path] = typer.Option(
        None, exists=True, dir_okay=False, help="definitions.yaml to use (default: packaged example template)."),
    agents: Optional[Path] = typer.Option(
        None, exists=True, dir_okay=False, help="agents.yaml to use (default: packaged template)."),
    domain_reference: Optional[Path] = typer.Option(
        None, exists=True, dir_okay=False, help="Markdown domain reference (default: packaged example template)."),
    no_domain_reference: bool = typer.Option(False, help="Run without a domain reference."),
    start: bool = typer.Option(True, help="Start the pipeline immediately."),
    runs_dir: Optional[Path] = RunsDir,
):
    """Create a new run (and start it). The study files are copied into the run directory."""
    if not (request or "").strip() and not (query or "").strip():
        raise typer.BadParameter("Give a REQUEST to build the query from, or --query.")
    cfg = RunConfig(end_to_end=end_to_end)
    cfg.scopus.max_results = max_results
    if no_domain_reference:
        cfg.files.domain_reference = None
    r = runtime.create_run(request, name=name, query=query, config=cfg, runs_dir=runs_dir,
                           agents_file=agents, definitions_file=definitions,
                           domain_reference=domain_reference)
    typer.echo(f"Created {r.root}")
    if start:
        _print_status(_guard(runtime.advance, r))


@app.command("run")
def run_(run: str, runs_dir: Optional[Path] = RunsDir):
    """Start, resume or continue a run until the next review gate."""
    _print_status(_guard(runtime.advance, _open(run, runs_dir)))


@app.command()
def status(run: str, runs_dir: Optional[Path] = RunsDir):
    """Show stage status and any pending review."""
    _print_status(runtime.get_status(_open(run, runs_dir)))


@app.command()
def approve(run: str, runs_dir: Optional[Path] = RunsDir):
    """Approve the pending review and continue."""
    _print_status(_guard(runtime.decide, _open(run, runs_dir), "approve"))


@app.command()
def rerun(run: str, feedback: Optional[str] = typer.Option(None, "-f", "--feedback"),
          runs_dir: Optional[Path] = RunsDir):
    """Rerun the stage under review, optionally with feedback for its agent."""
    _print_status(_guard(runtime.decide, _open(run, runs_dir), "rerun", feedback))


@app.command()
def abort(run: str, runs_dir: Optional[Path] = RunsDir):
    """Stop the run at the pending review."""
    _print_status(_guard(runtime.decide, _open(run, runs_dir), "abort"))


@app.command()
def restart(run: str, stage: str = typer.Option(..., "--from", help="Stage to run again from."),
            redo_all: bool = typer.Option(False, "--all", help="Redo every paper in that stage, not only changed ones."),
            runs_dir: Optional[Path] = RunsDir):
    """Run a run again from a stage (also a finished one)."""
    from .config import STAGES

    if stage not in STAGES:
        raise typer.BadParameter(f"--from must be one of: {', '.join(STAGES)}")
    _print_status(_guard(runtime.restart, _open(run, runs_dir), stage, redo_all))


@app.command()
def pause(run: str, runs_dir: Optional[Path] = RunsDir):
    """Finish and save the work in progress, then stop (resume with `run`)."""
    runtime.pause(_open(run, runs_dir))
    typer.echo("Pause requested.")


@app.command()
def cancel(run: str, runs_dir: Optional[Path] = RunsDir):
    """Stop the running stage at its next safe point, dropping the work in progress."""
    runtime.cancel(_open(run, runs_dir))
    typer.echo("Cancel requested.")


@app.command()
def ui(port: int = typer.Option(8765, help="Port on 127.0.0.1."),
       open_browser: bool = typer.Option(True, help="Open the browser."),
       runs_dir: Optional[Path] = RunsDir):
    """Start the local web interface (bound to 127.0.0.1 only)."""
    import threading
    import webbrowser

    import uvicorn

    from .web.app import create_app

    url = f"http://127.0.0.1:{port}"
    if open_browser:
        threading.Timer(1.5, webbrowser.open, args=[url]).start()
    typer.echo(f"ReproChecker UI on {url} (Ctrl+C to stop)")
    uvicorn.run(create_app(runs_dir), host="127.0.0.1", port=port, log_level="warning")


@app.command("list")
def list_(runs_dir: Optional[Path] = RunsDir):
    """List runs."""
    for r in Run.list_runs(runs_dir):
        m = r.manifest
        typer.echo(f"{m['name']:<45} {m['status']:<28} {m['created_at']}")


def _set_dotted(data: dict, dotted: str, value: str) -> None:
    *path, last = dotted.split(".")
    node = data
    for p in path:
        node = node.setdefault(p, {})
    node[last] = yaml.safe_load(value)  # "50" -> 50, "true" -> True, "null" -> None


@app.command()
def config(run: str, set_: list[str] = typer.Option([], "--set", help="key.path=value (repeatable)"),
           schema: bool = typer.Option(False, help="Print the JSON schema instead."),
           runs_dir: Optional[Path] = RunsDir):
    """Show or change a run's configuration (run.yaml)."""
    if schema:
        typer.echo(json.dumps(RunConfig.model_json_schema(), indent=2))
        return
    r = _open(run, runs_dir)
    if set_:
        data = r.config.model_dump(mode="json")
        for item in set_:
            key, _, value = item.partition("=")
            _set_dotted(data, key.strip(), value)
        r.save_config(RunConfig.model_validate(data))  # validates before saving
    typer.echo((r.root / "run.yaml").read_text(encoding="utf-8"))


@app.command()
def usage(run: str, runs_dir: Optional[Path] = RunsDir):
    """Token usage per agent/model, from logs/trace.jsonl."""
    totals = summarize_usage(_open(run, runs_dir).root / "logs" / "trace.jsonl")
    if not totals:
        typer.echo("No LLM calls recorded.")
        return
    typer.echo(f"{'agent | model':<50} {'calls':>6} {'input':>10} {'output':>10} {'reasoning':>10} {'total':>10}")
    for key, t in sorted(totals.items(), key=lambda kv: kv[0] == "TOTAL"):
        typer.echo(f"{key:<50} {t['calls']:>6} {t['input_tokens']:>10} {t['output_tokens']:>10} "
                   f"{t['reasoning_tokens']:>10} {t['total_tokens']:>10}")


if __name__ == "__main__":
    app()
