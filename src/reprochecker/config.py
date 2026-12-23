"""Run configuration.

A `RunConfig` is created when a run starts, saved as `run.yaml` inside the
run directory, and re-read by every stage. Editing `run.yaml` (by hand, from the
UI's Config tab, or via the CLI) changes how the remaining stages behave.

The UI builds its Config form from `RunConfig.model_json_schema()`, so any
field added here shows up there automatically. Keep `description=` texts
short and human-readable: they become the form's help text.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

GateMode = Literal["auto", "review"]

# Pipeline stages, in execution order. Each one has a gate after it.
STAGES: tuple[str, ...] = (
    "build_query",
    "scopus_search",
    "screen_abstracts",
    "acquire_fulltext",
    "analyze_papers",
    "check_links",
    "research_datasets",
    "assess_description",
    "assess_papers",
    "export",
)


def default_runs_dir() -> Path:
    return Path(os.environ.get("REPROCHECKER_RUNS_DIR", Path.cwd() / "runs"))


class GateConfig(BaseModel):
    """Per-stage gate: `review` pauses after the stage until a human decides; `auto` continues."""

    build_query: GateMode = Field("review", description="Review the generated Scopus query before searching.")
    scopus_search: GateMode = Field("review", description="Review/edit scopus_search.csv before screening.")
    screen_abstracts: GateMode = Field("review", description="Review abstract screening decisions.")
    acquire_fulltext: GateMode = Field("review", description="Pause to add missing PDFs by hand.")
    analyze_papers: GateMode = Field("auto", description="Review per-paper dataset/method analyses.")
    check_links: GateMode = Field("auto", description="Review the landing pages and the checked links.")
    research_datasets: GateMode = Field("review", description="Review new dataset availability entries.")
    assess_description: GateMode = Field("auto", description="Review the description assessments of the datasets and methods.")
    assess_papers: GateMode = Field("review", description="Review the final per-paper reproducibility reports.")
    export: GateMode = Field("auto", description="Review the exported results.")


class LLMConfig(BaseModel):
    default_model: str = Field(
        "openai:gpt-6-luna",
        description="`provider:model` used by agents that don't set their own model in agents.yaml.",
    )
    temperature: float | None = Field(
        None, description="Default temperature. Leave empty for models that don't accept one (reasoning models)."
    )
    max_parse_retries: int = Field(
        2, ge=0, description="Re-asks when an LLM output doesn't validate against its Pydantic model."
    )
    reflect_rounds: int = Field(
        1, ge=0, description="Reflection rounds after an answer (agents without tools): the model compares it with "
        "the request and either keeps it or gives a revised one. Stops at the first keep. 0 = off. "
    )


class ScopusConfig(BaseModel):
    api_key_env: str = Field("SCOPUS_API_KEY", description="Environment variable holding the Elsevier API key.")
    insttoken_env: str = Field("SCOPUS_INSTTOKEN", description="Optional institutional token, for use outside an entitled network.")
    view: Literal["COMPLETE", "STANDARD"] = Field(
        "COMPLETE", description="COMPLETE includes abstracts (needs an entitled network or token). STANDARD has no abstracts."
    )
    page_size: int = Field(25, ge=1, le=200, description="Results per request (COMPLETE view allows max 25).")
    max_results: int | None = Field(None, ge=1, description="Stop after this many records. Empty = all.")
    timeout_s: float = Field(60.0, description="HTTP timeout per request.")


class PaperConfig(BaseModel):
    multi_run_count: int = Field(0, ge=1, description="Independent analysis passes per paper, merged by vote.")
    max_retries_per_paper: int = Field(
        3, ge=0, description="Retries per paper per stage before it's flagged FAILED in scopus_search.csv."
    )
    min_votes: int = Field(2, ge=1, description="Passes that must report a dataset/method for it to be kept (capped at the number of passes).")
    method_merge: Literal["votes", "largest_pass"] = Field(
        "votes", description="How the passes' methods are merged: by vote (min_votes), or by keeping the pass "
        "that lists the most methods. Datasets are always merged by vote.")
    verbatim_max_retries: int = Field(3, ge=0, description="Re-asks when a reported link isn't found in the full text.")
    verbatim_min_score: int = Field(80, ge=0, le=100, description="Not used by the current analysis, which checks reported links only.")
    concurrency: int = Field(4, ge=1, description="Papers processed in parallel.")
    max_text_chars: int = Field(400_000, ge=10_000, description="Full text sent to the paper analyzer is cut at this length.")


class FulltextConfig(BaseModel):
    """Where the publications' PDFs are: files named <EID>.pdf in one directory."""

    pdf_dir: str | None = Field(
        None,
        description="Directory with the publications' PDFs (<EID>.pdf); downloads are saved there too. "
                    "Empty = pdfs/ in the run directory.",
    )
    elsevier_api: bool = Field(True, description="Download Elsevier (ScienceDirect) articles with the Scopus API key.")
    unpaywall_email_env: str = Field(
        "UNPAYWALL_EMAIL", description="Environment variable with the contact e-mail Unpaywall requires (empty = skip)."
    )
    timeout_s: float = Field(60.0, description="HTTP timeout per download.")


class LinksConfig(BaseModel):
    """Checking the links papers report."""

    max_links_per_paper: int = Field(
        15, ge=0, description="Links checked per paper. Every link that loads is also inspected by an agent "
                              "(does the content belong to the paper?)."
    )
    max_followed_links_per_paper: int = Field(
        6, ge=0, description="Links followed one step from an accessible page of the publication (for example a "
                             "data record its README links), in addition to those the paper reports."
    )
    timeout_s: float = Field(20.0, description="HTTP timeout per link.")


class FilesConfig(BaseModel):
    """Run inputs that define the study. Paths are relative to the run directory (or absolute)."""

    agents: str = Field("agents.yaml", description="Agent prompts, models and output models.")
    definitions: str = Field(
        "definitions.yaml", description="Study description, label classes and output schemas."
    )
    domain_reference: str | None = Field(
        "domain_reference.md",
        description="Domain background given to agents with `domain_reference: true`. Empty = none.",
    )


class TracingConfig(BaseModel):
    enabled: bool = Field(True, description="Write logs/trace.jsonl (LLM calls, tokens, stages, gates).")
    log_prompts: bool = Field(False, description="Also store full prompts and responses in the trace (large).")


class RunConfig(BaseModel):
    end_to_end: bool = Field(
        False, description="Ignore all gates and run every stage without pausing."
    )
    files: FilesConfig = Field(default_factory=FilesConfig)
    gates: GateConfig = Field(default_factory=GateConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    scopus: ScopusConfig = Field(default_factory=ScopusConfig)
    papers: PaperConfig = Field(default_factory=PaperConfig)
    fulltext: FulltextConfig = Field(default_factory=FulltextConfig)
    links: LinksConfig = Field(default_factory=LinksConfig)
    tracing: TracingConfig = Field(default_factory=TracingConfig)

    def gate_mode(self, stage: str) -> GateMode:
        if self.end_to_end:
            return "auto"
        return getattr(self.gates, stage)

    # ---- persistence -------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)

    def save(self, path: Path) -> None:
        data = self.model_dump(mode="json")
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
